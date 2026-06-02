import importlib
import json
import pkgutil
from typing import Any

from loguru import logger

import app.agent.tools
from app.agent.tools.base import Tool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._load_native_tools()
        self._HINT = "\n\n[Analyze the error above and try a different approach.]"

    def _load_native_tools(self) -> None:
        """Import all modules under app.agent.tools.* to trigger subclass registration."""

        for _, module_name, _ in pkgutil.iter_modules(app.agent.tools.__path__):
            if module_name in ("base", "registry", "mcp", "shutdown"):
                continue
            try:
                importlib.import_module(f"app.agent.tools.{module_name}")
            except Exception as e:
                logger.warning(
                    f"[Tool Registry]: Failed to import tools.{module_name}: {e}"
                )

        for cls in Tool.__subclasses__():
            if cls.__name__ in ("MCPTool", "ShutdownTool"):
                continue  # it would loaded separately if any
            try:
                instance = cls()
                self._tools[instance.name] = instance
                logger.debug(f"[Tool Registry]: Loaded native tool: '{instance.name}'")
            except Exception as e:
                logger.warning(f"[Tool Registry]: Failed to load {cls.__name__}: {e}")

    def load_external_tools(self, tools: list[Tool]):
        """Load any external tools at runtime"""
        for t in tools:
            self.register(t)

    def register(self, tool: Tool) -> None:
        """Register a tool at runtime."""
        self._tools[tool.name] = tool
        logger.debug(f"[Tool Registry]: Loaded external tool: '{tool.name}'")

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    async def execute(self, name: str, args: str) -> str:
        """Execute a tool by name with given parameters."""

        tool = self._tools.get(name)
        if not tool:
            return (
                f"Error: Tool '{name}' not found. Available: {', '.join(self.tool_names)}"
                + self._HINT
            )

        try:
            params: dict[str, Any] = json.loads(args)
        except json.JSONDecodeError as e:
            return (
                f"Error: Invalid parameters for tool '{name}'. Encountered json.JSONDecodeError: {e}"
                + self._HINT
            )

        try:
            cast_params = tool.cast_params(params)
            errors = tool.validate_params(cast_params)
            if errors:
                return (
                    f"Error: Invalid parameters for tool '{name}': "
                    + "; ".join(errors)
                    + self._HINT
                )
            return await tool.execute(cast_params)
        except Exception as e:
            return f"Error executing {name}: {str(e)}" + self._HINT

    @property
    def tool_names(self) -> list[str]:
        """Get list of registered tool names."""
        return list(self._tools.keys())

    def get_tool_definitions(self):
        return [tool.to_schema() for tool in self._tools.values()]
