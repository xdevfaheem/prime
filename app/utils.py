import asyncio
import contextlib

from loguru import logger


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
