from __future__ import annotations

import json
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from loguru import logger

from app.agent.tools.base import Tool
from app.core.config import settings


class MCPTool(Tool):
    """A Tool that delegates execution to an MCP server tool via a live session."""

    def __init__(self, server_name: str, tool_info: Any, session: Any):
        self._server_name = server_name
        self._tool_info = tool_info
        self._session = session

    @property
    def name(self) -> str:
        # Prefix with server name to avoid name collisions across servers
        return f"{self._server_name}__{self._tool_info.name}"

    @property
    def description(self) -> str:
        return f"[MCP:{self._server_name}] " + (
            self._tool_info.description or self._tool_info.name
        )

    @property
    def parameters(self) -> dict[str, Any]:
        schema = self._tool_info.inputSchema
        if isinstance(schema, dict):
            return schema
        return {"type": "object", "properties": {}, "required": []}

    async def execute(self, params: dict[str, Any]) -> str:
        try:
            result = await self._session.call_tool(
                self._tool_info.name,  # use original name, not prefixed
                arguments=params,
            )
            # MCP result.content is a list of content blocks
            parts: list[str] = []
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
    """MCP Bridge: connects to Model Context Protocol servers and exposes their tools.

    Supports two transport types:
    stdio  — spawns a local subprocess (e.g. npx @modelcontextprotocol/server-filesystem)
    sse    — connects to a remote HTTP/SSE endpoint (e.g. a hosted MCP server)

    The MCPTool instances hold a reference to their live session and
    call session.call_tool() on execute(). Sessions are kept alive for the
    duration of the process via AsyncExitStack.
    """

    def __init__(self, mcp_server_json_path: Path):

        self._configs = self.load_config(mcp_server_json_path)
        self._stack = AsyncExitStack()
        self._tools: list[MCPTool] = []

    async def connect(self) -> None:
        """Connect to all configured MCP servers. Call once at startup."""
        await self._stack.__aenter__()
        for cfg in self._configs:
            try:
                await self._connect_server(cfg)
            except Exception as e:
                logger.error(
                    f"[MCP]: Failed to connect to '{cfg.get('name', '?')}': {e}"
                )

    async def _connect_server(self, cfg: dict) -> None:
        server_name = cfg["name"]
        transport = cfg.get("type", "stdio").lower()

        if transport == "stdio":
            await self._connect_stdio(server_name, cfg)
        elif transport in ("sse", "http"):
            await self._connect_sse(server_name, cfg)
        else:
            logger.warning(
                f"[MCP]: Unknown transport '{transport}' for server '{server_name}'"
            )

    async def _connect_stdio(self, name: str, cfg: dict) -> None:
        try:
            from mcp import ClientSession  # type: ignore
            from mcp.client.stdio import (  # type: ignore
                StdioServerParameters,
                stdio_client,
            )
        except ImportError:
            logger.error("[MCP]: 'mcp' package not installed. Run: pip install mcp")
            return

        params = StdioServerParameters(
            command=cfg["command"],
            args=cfg.get("args", []),
            env=cfg.get("env"),
        )
        read, write = await self._stack.enter_async_context(stdio_client(params))
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        await self._register_server_tools(name, session)
        logger.info(f"[MCP]: Connected to stdio server '{name}'")

    async def _connect_sse(self, name: str, cfg: dict) -> None:
        try:
            from mcp import ClientSession  # type: ignore
            from mcp.client.sse import sse_client  # type: ignore
        except ImportError:
            logger.error("[MCP]: 'mcp' package not installed. Run: pip install mcp")
            return

        url = cfg["url"]
        headers = cfg.get("headers", {})
        read, write = await self._stack.enter_async_context(
            sse_client(url, headers=headers)
        )
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        await self._register_server_tools(name, session)
        logger.info(f"[MCP]: Connected to SSE server '{name}' at {url}")

    async def _register_server_tools(self, server_name: str, session: Any) -> None:
        tools_result = await session.list_tools()
        for tool_info in tools_result.tools:
            mcp_tool = MCPTool(server_name, tool_info, session)
            self._tools.append(mcp_tool)
            logger.debug(f"[MCP]: Registered tool '{mcp_tool.name}'")

        logger.info(
            f"[MCP]: '{server_name}' → {len(tools_result.tools)} tools registered"
        )

    def get_tools(self) -> list[MCPTool] | None:
        """Return all MCP tools discovered across all connected servers."""
        return self._tools

    async def close(self) -> None:
        await self._stack.aclose()
        logger.info("[MCP]: All server connections closed.")

    @staticmethod
    def load_config(config_path: Path) -> list[dict]:
        """Load server configs from a JSON file (falls back to ~/.jarvis/mcp_servers.json)."""
        if not config_path.exists():
            return []
        try:
            return json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"[MCP]: Could not load config from {config_path}: {e}")
            return []
