from __future__ import annotations

import asyncio
import json
from datetime import date, datetime
from pathlib import Path

from loguru import logger

from app.core.config import settings

_JOBS_FILE = Path(settings.WORKSPACE_DIR_PATH) / ".jarvis" / "cron_jobs.json"
_TICK_SECONDS = 30


def _load_jobs() -> list[dict]:
    if not _JOBS_FILE.exists():
        return []
    try:
        return json.loads(_JOBS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_jobs(jobs: list[dict]) -> None:
    try:
        _JOBS_FILE.write_text(
            json.dumps(jobs, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as e:
        logger.warning(f"[Cron]: Failed to save jobs: {e}")


class CronService:
    """Cron service: polls scheduled jobs and fires them into the pipeline.

    Two firing modes:
    speak → message put directly into response_queue (TTS speaks it immediately)
    query → message put into text_queue (Agent processes it as a user turn)

    Loop runs every TICK_SECONDS. For at_time jobs we track last_run date so we
    fire exactly once per day. For interval_seconds jobs we compare against last_run
    timestamp. All state is persisted back to the JSON file after each run.
    """

    def __init__(
        self,
        response_queue: asyncio.Queue,  # for 'speak' jobs → TTS
        text_queue: asyncio.Queue,  # for 'query' jobs → Agent
    ):
        self._response_q = response_queue
        self._text_q = text_queue
        self.running = True

    async def run(self) -> None:
        logger.info("[Cron]: Started.")
        while self.running:
            await asyncio.sleep(_TICK_SECONDS)
            try:
                await self._tick()
            except Exception as e:
                logger.error(f"[Cron]: Tick error: {e}")

    async def _tick(self) -> None:
        jobs = _load_jobs()
        now = datetime.now()
        changed = False

        for job in jobs:
            if not job.get("enabled", True):
                continue
            if await self._is_due(job, now):
                await self._fire(job, now)
                job["last_run"] = now.isoformat()
                changed = True

        if changed:
            _save_jobs(jobs)

    async def _is_due(self, job: dict, now: datetime) -> bool:
        last_run_str: str | None = job.get("last_run")

        # ── interval_seconds ──────────────────────────────────────────────────
        if "interval_seconds" in job:
            interval = int(job["interval_seconds"])
            if not last_run_str:
                return True  # never run — fire immediately
            last = datetime.fromisoformat(last_run_str)
            return (now - last).total_seconds() >= interval

        # ── at_time ───────────────────────────────────────────────────────────
        if "at_time" in job:
            try:
                target_h, target_m = map(int, job["at_time"].split(":"))
            except ValueError:
                logger.warning(
                    f"[Cron]: Invalid at_time '{job['at_time']}' in job '{job['name']}'"
                )
                return False

            # Weekday filter (0=Mon ... 6=Sun)
            weekdays: list[int] | None = job.get("weekdays")
            if weekdays is not None and now.weekday() not in weekdays:
                return False

            # Check window: within TICK_SECONDS seconds past the target time
            target_seconds = target_h * 3600 + target_m * 60
            now_seconds = now.hour * 3600 + now.minute * 60 + now.second
            if not (target_seconds <= now_seconds < target_seconds + _TICK_SECONDS):
                return False

            # Make sure we haven't already fired today
            if last_run_str:
                last_date = datetime.fromisoformat(last_run_str).date()
                if last_date == date.today():
                    return False

            return True

        return False

    async def _fire(self, job: dict, now: datetime) -> None:
        name = job.get("name", "?")
        message: str = job.get("message", "")
        job_type: str = job.get("job_type", "speak")

        logger.info(f"[Cron]: Firing job '{name}' (type={job_type}): {message[:60]}")

        if job_type == "speak":
            await self._response_q.put(message)
        elif job_type == "query":
            await self._text_q.put(message)
        else:
            logger.warning(f"[Cron]: Unknown job_type '{job_type}' for job '{name}'")
