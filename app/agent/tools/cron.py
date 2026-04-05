import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.agent.tools.base import Tool
from app.core.config import settings

_JOBS_FILE = Path(settings.WORKSPACE_DIR_PATH) / "cron_jobs.json"


def _load_jobs() -> list[dict]:
    if not _JOBS_FILE.exists():
        return []
    try:
        return json.loads(_JOBS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_jobs(jobs: list[dict]) -> None:
    _JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _JOBS_FILE.write_text(
        json.dumps(jobs, indent=2, ensure_ascii=False), encoding="utf-8"
    )


class AddCronJobTool(Tool):
    name = "add_cron_job"
    description = (
        "Schedule a recurring job. "
        "Use for things like daily briefings, reminders, or periodic checks. "
        "Provide either 'interval_seconds' (e.g. 3600 for hourly) or "
        "'at_time' (e.g. '08:30' for daily at 8:30am). "
        "job_type: 'speak' to say the message directly, 'query' to process it as a user request."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "A short label for this job."},
            "message": {
                "type": "string",
                "description": "What to say or query at the scheduled time.",
            },
            "job_type": {
                "type": "string",
                "enum": ["speak", "query"],
                "description": "'speak' = say it directly, 'query' = send to LLM.",
            },
            "interval_seconds": {
                "type": "integer",
                "description": "Repeat every N seconds. Use this OR at_time.",
                "minimum": 60,
            },
            "at_time": {
                "type": "string",
                "description": "Daily time in HH:MM format (24h). Use this OR interval_seconds.",
            },
            "weekdays": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0, "maximum": 6},
                "description": "Days to run (0=Mon...6=Sun). Omit for every day.",
            },
        },
        "required": ["name", "message", "job_type"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        if not params.get("interval_seconds") and not params.get("at_time"):
            return "Error: provide either 'interval_seconds' or 'at_time'."

        job = {
            "id": str(uuid.uuid4())[:8],
            "name": params["name"],
            "message": params["message"],
            "job_type": params.get("job_type", "speak"),
            "enabled": True,
            "created_at": datetime.now().isoformat(),
            "last_run": None,
        }
        if params.get("interval_seconds"):
            job["interval_seconds"] = int(params["interval_seconds"])
        if params.get("at_time"):
            job["at_time"] = params["at_time"]
        if params.get("weekdays"):
            job["weekdays"] = params["weekdays"]

        jobs = _load_jobs()
        jobs.append(job)
        _save_jobs(jobs)
        return f"Job '{job['name']}' scheduled (id: {job['id']})."


class ListCronJobsTool(Tool):
    name = "list_cron_jobs"
    description = "List all scheduled cron jobs."
    parameters = {"type": "object", "properties": {}, "required": []}
    filler_phrase = None

    async def execute(self, params: dict[str, Any]) -> str:
        jobs = _load_jobs()
        if not jobs:
            return "No scheduled jobs."
        lines = []
        for j in jobs:
            schedule = (
                f"every {j['interval_seconds']}s"
                if "interval_seconds" in j
                else f"daily at {j['at_time']}"
            )
            status = "enabled" if j.get("enabled", True) else "disabled"
            lines.append(
                f"[{j['id']}] {j['name']} — {j['message'][:40]} | {schedule} | {status}"
            )
        return "\n".join(lines)


class RemoveCronJobTool(Tool):
    name = "remove_cron_job"
    description = "Remove a scheduled cron job by its ID."
    parameters = {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "description": "The job ID to remove."}
        },
        "required": ["job_id"],
    }
    filler_phrase = None

    async def execute(self, params: dict[str, Any]) -> str:
        job_id: str = params["job_id"]
        jobs = _load_jobs()
        before = len(jobs)
        jobs = [j for j in jobs if j["id"] != job_id]
        if len(jobs) == before:
            return f"No job found with id '{job_id}'."
        _save_jobs(jobs)
        return f"Job '{job_id}' removed."
