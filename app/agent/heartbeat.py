import asyncio
import json
from datetime import datetime
from pathlib import Path

from loguru import logger

from app.core.config import settings

_REMINDERS_FILE = Path(settings.WORKSPACE_DIR_PATH) / "reminders.json"
_TICK_SECONDS = 15


def _load_reminders() -> list[dict]:
    if not _REMINDERS_FILE.exists():
        return []
    try:
        return json.loads(_REMINDERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_reminders(reminders: list[dict]) -> None:
    try:
        _REMINDERS_FILE.write_text(
            json.dumps(reminders, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as e:
        logger.warning(f"[Heartbeat]: Failed to save reminders: {e}")


class Heartbeat:
    """Heartbeat: fires short-term one-shot reminders set via the set_reminder tool.

    Distinct from cron (which handles recurring scheduled jobs). Reminders are
    single-fire events with a timestamp; once fired they're removed from the file.

    Polls every TICK_SECONDS. Fires into response_queue so TTS speaks them.
    """

    def __init__(self, response_queue: asyncio.Queue):
        self._queue = response_queue
        self.running = True

    async def run(self) -> None:
        logger.info("[Heartbeat]: Started.")
        while self.running:
            await asyncio.sleep(_TICK_SECONDS)
            try:
                await self._tick()
            except Exception as e:
                logger.error(f"[Heartbeat]: Error: {e}")

    async def _tick(self) -> None:
        reminders = _load_reminders()
        now = datetime.now().timestamp()

        due = [r for r in reminders if r.get("fire_at", 0) <= now]
        pending = [r for r in reminders if r.get("fire_at", 0) > now]

        for r in due:
            msg = r.get("message", "")
            logger.info(f"[Heartbeat]: Reminder due: {msg!r}")
            await self._queue.put(f"Reminder: {msg}")

        if due:
            _save_reminders(pending)
