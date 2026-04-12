"""
Composio Bridge — Direct Execution, Native Tools.

Fetches exact tool schemas from Composio for a declared list of slugs,
wraps each one as a Tool subclass compatible with ToolRegistry, and
executes via composio.tools.execute() (no provider package, no sessions).

Config: workspace/composio.json
Install: pip install composio-core
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from composio import Composio
from composio.core.models.tools import ToolExecutionResponse
from composio.core.provider._openai import OpenAIProvider
from loguru import logger

from app.agent.tools.base import Tool
from app.core.config import settings

# ── Per-tool wrapper ──────────────────────────────────────────────────────────


class ComposioTool(Tool):
    """
    Thin wrapper that makes a single Composio tool look like a native Tool.
    Schema comes straight from Composio; execution goes back through
    composio.tools.execute() with no LLM in the loop.
    """

    def __init__(
        self,
        slug,
        desc: str,
        params: dict[str, Any],
        client: Composio,
    ):
        self._name = slug
        self._description = desc
        self._parameters = params
        self._client = client

    # ── Tool ABC ──────────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description or f"Composio tool: {self.name}"

    @property
    def parameters(self) -> dict[str, Any]:
        # Composio returns the full OpenAI-style function object;
        # we only need the parameters block for our registry.
        return self._parameters or {"type": "object", "properties": {}}

    def _format_result(self, result: ToolExecutionResponse) -> str:
        """Serialize a Composio ToolExecuteResponse to a plain string."""

        if result.get("successful"):
            data = result.get("data", {})
            return json.dumps(data, ensure_ascii=False, default=str)
        else:
            return f"Tool failed: {result.get('error', 'unknown error')}"

    async def execute(self, params: dict[str, Any]) -> str:
        try:
            result = self._client.tools.execute(
                self._name,
                user_id=settings.COMPOSIO_USER_ID,
                arguments=params,
                dangerously_skip_version_check=True,
            )
        except Exception as e:
            return f"Composio tool '{self._name}' failed: {e}"
        return self._format_result(result)


class ComposioBridge:
    """Composio Integration from turn composio tool into native Tool"""

    def __init__(self):
        self._tools: list[ComposioTool] = []

    def load(self):
        """
        Reads config, fetches schemas, builds wrappers.
        Call once at pipeline start — synchronous because Composio's core SDK
        is synchronous for schema fetching (execution is also synchronous but
        runs in a thread via asyncio.to_thread inside the registry).
        Returns the list of tools (also stored on self._tools).
        """

        slugs = list(settings.COMPOSIO_TOOLKITS_WITH_VERSIONS.keys())

        if not slugs:
            logger.info("[Composio]: No tools declared — skipping.")
            return []

        # initiate client
        client = Composio(
            api_key=settings.COMPOSIO_API_KEY,
            provider=OpenAIProvider(),
            toolkit_versions=settings.COMPOSIO_TOOLKITS_WITH_VERSIONS,
        )

        # create session
        try:
            session = client.create(
                user_id=settings.COMPOSIO_USER_ID,
                toolkits={"enable": slugs},
                workbench={"enable": False},
                manage_connections=False,
            )
        except Exception as e:
            logger.error(f"[Composio]: Session creation failed: {e}")
            return

        # get meta tools as native oai's ones
        try:
            raw_tools = session.tools()
        except Exception as e:
            logger.error(f"[Composio]: Failed to fetch tool schemas: {e}")
            return []

        for tool in raw_tools:
            tool_function = tool["function"]
            tool_name = tool_function["name"]
            tool_description = tool_function["description"]
            tool_params = tool_function["parameters"]
            self._tools.append(
                ComposioTool(tool_name, tool_description, tool_params, client)
            )
            logger.debug(f"[Composio]: Loaded tool '{tool_name}'")

    async def get_tools(self) -> list[ComposioTool]:
        await asyncio.to_thread(self.load)
        return self._tools
