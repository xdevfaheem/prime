import json

from loguru import logger

from app.agent.tools.base import Tool
from app.agent.tools.calculator import CalculatorTool
from app.agent.tools.mcp import MCPClient
from app.agent.tools.memory import RecallMemoryTool, StoreMemoryTool
from app.agent.tools.shell import ShellTool
from app.agent.tools.system import SystemInfoTool
from app.core.config import settings

class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._definitions: list[dict] = []
        self._HINT = "\n\n[Analyze the error above and try a different approach.]"
        self._mcp = MCPClient(settings.WORKSPACE_DIR_PATH / "mcp_servers.json")

    async def load(self):
        # load native tools
        native_tools: list[Tool] = [
            CalculatorTool(),
            StoreMemoryTool(),
            RecallMemoryTool(),
            SystemInfoTool(),
            ShellTool(),
        ]
        for t in native_tools:
            self._tools[t.name] = t
        logger.info(f"[Tool Registry]: Loaded {len(native_tools)} native tools")

        # load external tools
        try:
            for t in await self._mcp.connect_load_tools():
                self._tools[t.name] = t
            logger.info(
                f"[Tool Registry]: Loaded {len(self._tools) - len(native_tools)} external tools"
            )
        except Exception as e:
            logger.error(f"[Tool Registry]: MCP init failed: {e}")

        self._definitions = [t.to_schema() for t in self._tools.values()]

    async def close(self):
        await self._mcp.close()
        if shell := self._tools.get("run_shell_command"):
            await shell.close()

    async def execute(self, name: str, args: str) -> str:
        """Execute a tool by name with given parameters."""

        tool = self._tools.get(name)
        if not tool:
            return (
                f"Error: Tool '{name}' not found. Available: {', '.join(self.tool_names)}"
                + self._HINT
            )

        try:
            params = json.loads(args)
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
            logger.debug(f"[Tool]: {name}({args})")
            response = await tool.execute(cast_params)
            logger.debug(f"[Tool]: Result - {response}")
            return response

        except Exception as e:
            return f"Error executing {name}: {str(e)}" + self._HINT

    @property
    def tool_names(self) -> list[str]:
        """Get list of registered tool names."""
        return list(self._tools.keys())

    def get_definitions(self):
        return self._definitions
