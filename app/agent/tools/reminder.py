from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

from app.agent.tools.base import Tool
from app.core.config import settings

_REMINDERS_FILE = settings.WORKSPACE_DIR_PATH / "reminders.json"


class SetReminderTool(Tool):
    """schedules a one-shot reminder spoken by TTS."""

    name = "set_reminder"
    description = (
        "Set a one-time reminder that fires after a given number of minutes. "
        "You'll get the reminder later to remind the user, when the specified time comes. "
        "For recurring reminders use add_cron_job instead."
    )
    parameters = {
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "What to remind the user about.",
            },
            "minutes": {
                "type": "integer",
                "description": "Minutes from now to fire the reminder.",
                "minimum": 1,
            },
        },
        "required": ["message", "minutes"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        message: str = params["message"]
        minutes: int = int(params["minutes"])

        _REMINDERS_FILE.parent.mkdir(parents=True, exist_ok=True)

        reminders: list[dict] = []
        if _REMINDERS_FILE.exists():
            try:
                reminders = json.loads(_REMINDERS_FILE.read_text(encoding="utf-8"))
            except Exception:
                reminders = []

        fire_at = datetime.now().timestamp() + minutes * 60
        reminders.append(
            {
                "id": str(uuid.uuid4())[:8],
                "message": message,
                "fire_at": fire_at,
                "set_at": datetime.now().isoformat(),
            }
        )

        _REMINDERS_FILE.write_text(
            json.dumps(reminders, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        return f"Reminder set: '{message}' in {minutes} minute{'s' if minutes != 1 else ''}."


def load_due_reminders() -> list[str]:
    """Return messages for all reminders that are due now, removing them from disk."""
    if not _REMINDERS_FILE.exists():
        return []
    try:
        reminders: list[dict] = json.loads(_REMINDERS_FILE.read_text())
    except Exception:
        return []

    now = datetime.now().timestamp()
    due = [r["message"] for r in reminders if r["fire_at"] <= now]
    pending = [r for r in reminders if r["fire_at"] > now]

    if due:
        _REMINDERS_FILE.write_text(json.dumps(pending, indent=2))

    return due
