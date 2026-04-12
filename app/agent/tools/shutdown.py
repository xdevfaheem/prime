import asyncio
from typing import Any

from app.agent.tools.base import Tool


class ShutdownTool(Tool):
    """Let the agent gracefully shut itself down"""

    name = "shutdown_system"
    description = (
        "Shut down yourself, voice agent cleanly. "
        "Call this when the user asks you to stop, exit, quit, shut down, "
        "or turn off the system. follow it up with farewell message"
    )
    parameters = {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Optional short reason the agent is shutting down.",
            }
        },
        "required": [],
    }

    def __init__(self, shutdown_event: asyncio.Event):
        self._shutdown_event = shutdown_event

    async def execute(self, params: dict[str, Any]) -> str:
        reason = params.get("reason", "User requested shutdown.")
        self._shutdown_event.set()
        return f"Shutting down. Reason: {reason}"
