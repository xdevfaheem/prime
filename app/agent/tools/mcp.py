import json
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from mcp import ClientSession

from app.agent.tools.base import Tool


class MCPTool(Tool):
    """Wraps a single MCP server as a native Tool."""

    def __init__(self, server_name: str, tool_info: Any, session: Any):
        self._server_name = server_name
        self._tool_info = tool_info
        self._session = session

    @property
    def name(self) -> str:
        return f"{self._server_name}_{self._tool_info.name}"

    @property
    def description(self) -> str:
        return f"[MCP:{self._server_name}] " + (
            self._tool_info.description or self._tool_info.name
        )

    @property
    def parameters(self) -> dict[str, Any]:
        schema = self._tool_info.inputSchema
        return (
            schema
            if isinstance(schema, dict)
            else {"type": "object", "properties": {}, "required": []}
        )

    async def execute(self, params: dict[str, Any]) -> str:
        try:
            result = await self._session.call_tool(
                self._tool_info.name, arguments=params
            )
            parts = []
            for block in result.content or []:
                if hasattr(block, "text"):
                    parts.append(block.text)
                elif isinstance(block, dict):
                    parts.append(block.get("text", str(block)))
            return "\n".join(parts) if parts else "Done."

        except Exception as e:
            logger.error(
                f"[MCP:{self._server_name}]: Tool '{self._tool_info.name}' failed: {e}"
            )
            return f"MCP tool failed: {e}"


class MCPBridge:
    """Connects to MCP servers (stdio/sse/http) and exposes their tools.
    Sessions are kept alive for the process lifetime via AsyncExitStack.
    """

    def __init__(self, config_path: Path):
        self._configs = self._load_config(config_path)
        self._stack = AsyncExitStack()
        self._tools: list[MCPTool] = []

    async def connect(self) -> None:
        await self._stack.__aenter__()
        for cfg in self._configs:
            try:
                await self._connect(cfg)
            except Exception as e:
                logger.error(
                    f"[MCP]: Failed to connect to '{cfg.get('name', '?')}': {e}"
                )

    async def _connect(self, cfg: dict) -> None:
        name = cfg["name"]
        transport = cfg.get("type", "stdio").lower()

        if transport == "stdio":
            from mcp.client.stdio import StdioServerParameters, stdio_client

            params = StdioServerParameters(
                command=cfg["command"],
                args=cfg.get("args", []),
                env=cfg.get("env"),
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))

        elif transport == "sse":
            from mcp.client.sse import sse_client

            read, write = await self._stack.enter_async_context(
                sse_client(cfg["url"], headers=cfg.get("headers", {}))
            )

        elif transport == "http":
            from mcp.client.streamable_http import streamable_http_client

            client = await self._stack.enter_async_context(
                httpx.AsyncClient(
                    headers=cfg.get("headers", {}),
                    timeout=httpx.Timeout(30, read=300),
                    follow_redirects=True,
                )
            )
            read, write, _ = await self._stack.enter_async_context(
                streamable_http_client(cfg["url"], http_client=client)
            )
            logger.debug(f"{read, write}")

        else:
            logger.warning(f"[MCP]: Unknown transport '{transport}' for '{name}'")
            return

        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        await self._register_tools(name, session)
        logger.info(f"[MCP]: Connected to '{name}' ({transport})")

    async def _register_tools(self, server_name: str, session: Any) -> None:
        result = await session.list_tools()
        for tool_info in result.tools:
            tool = MCPTool(server_name, tool_info, session)
            self._tools.append(tool)
            logger.debug(f"[MCP]: Registered '{tool.name}'")
        logger.info(f"[MCP]: '{server_name}' → {len(result.tools)} tool(s)")

    def get_tools(self) -> list[MCPTool]:
        return self._tools

    async def close(self) -> None:
        await self._stack.aclose()
        logger.info("[MCP]: All connections closed.")

    @staticmethod
    def _load_config(path: Path) -> list[dict]:
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"[MCP]: Could not load config from {path}: {e}")
            return []
