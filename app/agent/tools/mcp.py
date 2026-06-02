import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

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

    # TODO: If a server dies during runtime, should remove its tools dynamically instead of keeping stale tool references alive.

    def __init__(self, config_path: Path):
        self._configs = self._load_config(config_path)
        self._stack = AsyncExitStack()
        self._tools: list[MCPTool] = []

    async def connect(self) -> None:
        await self._stack.__aenter__()

        for name, cfg in self._configs.items():
            logger.info(f"[MCP:{name}] Connecting...")

            try:
                if cfg.get("command"):
                    params = StdioServerParameters(
                        command=cfg["command"],
                        args=cfg.get("args", []),
                        env=cfg.get("env"),
                    )
                    read, write = await self._stack.enter_async_context(
                        stdio_client(params)
                    )

                elif cfg.get("url"):
                    if headers := cfg.get("headers"):
                        client = await self._stack.enter_async_context(
                            httpx.AsyncClient(
                                headers=headers,
                                follow_redirects=True,
                            )
                        )
                        read, write, _ = await self._stack.enter_async_context(
                            streamable_http_client(cfg["url"], http_client=client)
                        )
                    else:
                        read, write, _ = await self._stack.enter_async_context(
                            streamable_http_client(cfg["url"])
                        )

                else:
                    logger.warning(
                        f"[MCP]: '{name}', No command or url configured, skipping..."
                    )
                    continue

                session = await self._stack.enter_async_context(
                    ClientSession(read, write)
                )

                logger.info(f"[MCP:{name}] Initializing session...")
                await asyncio.wait_for(session.initialize(), timeout=10)

                logger.info(f"[MCP:{name}] Listing tools...")
                result = await asyncio.wait_for(session.list_tools(), timeout=10)

                for tool_info in result.tools:
                    tool = MCPTool(name, tool_info, session)
                    self._tools.append(tool)
                    logger.debug(f"[MCP]: Registered '{tool.name}'")

                logger.info(
                    f"[MCP]: '{name}' → {len(result.tools)} tool(s) registered."
                )

            except Exception as e:
                logger.error(
                    f"[MCP]: Failed to connect to '{cfg.get('name', '?')}': {e}"
                )

    def get_tools(self) -> list[MCPTool]:
        return self._tools

    async def close(self) -> None:
        await self._stack.aclose()
        logger.info("[MCP]: All connections closed.")

    @staticmethod
    def _load_config(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"[MCP]: Could not load config from {path}: {e}")
            return {}
