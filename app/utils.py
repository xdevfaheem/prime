import asyncio
import contextlib

from loguru import logger
from app.core.config import settings


def _find_commit_trigger(transcript: str, commit_words: list[str]) -> str | None:
    lower = transcript.lower().rstrip()
    for word in commit_words:
        if lower.endswith(word):
            prefix_len = len(lower) - len(word)
            if prefix_len == 0 or not lower[prefix_len - 1].isalnum():
                return word
    return None


def _make_task_guard(name: str):
    def _cb(task: asyncio.Task):
        if task.cancelled():
            return
        if (exc := task.exception()) is not None:
            logger.error(f"[Pipeline] Task '{name}' died: {exc!r}")

    return _cb


async def cancel_task(task: asyncio.Task | None):
    if task and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

def _contains_wake_word(transcript: str) -> bool:
    matched = settings.WAKE_WORDS in transcript.lower() #any(w.lower() in lower for w in settings.WAKE_WORDS)
    if matched:
        logger.info(f"[Pipeline]: Wake word detected in {transcript!r}")
    return matched

def _contains_stop_words(transcript: str) -> bool:
    lower = transcript.lower()
    matched = any(w.lower() in lower for w in settings.STOP_WORDS)
    if matched:
        logger.info(f"[Pipeline]: Stop word detected in {transcript!r}")
    return matched
