import json

import json_repair
from loguru import logger

import app.agent.tools  # noqa: F401
from app.agent.tools.base import Tool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._HINT = "\n\n[Analyze the error above and try a different approach.]"

        for cls in Tool.__subclasses__():
            if cls.__name__ in ("MCPTool"):
                continue
            instance = cls()
            self._tools[instance.name] = instance
            logger.debug(f"[Tool Registry]: Loaded native tool: '{instance.name}'")

    def load_external_tools(self, tools: list[Tool]):
        for t in tools:
            self._tools[t.name] = t
            logger.debug(f"[Tool Registry]: Loaded external tool: '{t.name}'")

    async def execute(self, name: str, args: str) -> str:
        """Execute a tool by name with given parameters."""

        tool = self._tools.get(name)
        if not tool:
            return (
                f"Error: Tool '{name}' not found. Available: {', '.join(self.tool_names)}"
                + self._HINT
            )

        try:
            params = json_repair.loads(args)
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

    def get_definitions(self):
        return [tool.to_schema() for tool in self._tools.values()]
