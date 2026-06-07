import asyncio
import contextlib
import re
import traceback

import yaml
from loguru import logger

from app.core.config import settings

_HAS_WORD = re.compile(r"\w")
_HARD = re.compile(r"[.!?।…]+\s*$")
_SOFT = re.compile(r"[,;:\-–—]\s*$")
_SOFT_MIN = 80
_MAX_BUF = 200
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_frontmatter(text: str) -> dict:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}
    try:
        return yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        return {}


def _speakable(text: str) -> bool:
    return bool(_HAS_WORD.search(text))


def _should_yield(buf: str) -> bool:
    s = buf.rstrip()
    if _HARD.search(s):
        return True
    if len(s) >= _SOFT_MIN and _SOFT.search(s):
        return True
    return len(s) >= _MAX_BUF


def _chunk_response(text: str):
    """Split completed response into TTS-ready chunks at sentence boundaries."""
    # Split on sentence-ending punctuation, keeping the delimiter
    sentences = re.split(r"(?<=[.!?।…])\s+", text.strip())
    buffer = ""
    for sentence in sentences:
        buffer += (" " if buffer else "") + sentence
        if _should_yield(buffer):
            yield buffer.strip()
            buffer = ""
    if buffer.strip() and _speakable(buffer):
        yield buffer.strip()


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
            tb = "".join(
                traceback.format_exception(
                    type(exc),
                    exc,
                    exc.__traceback__,
                )
            )

            logger.error(f"[Pipeline] Task '{name}' crashed\n{tb}")

    return _cb


async def cancel_task(task: asyncio.Task | None):
    if task and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def _contains_wake_word(transcript: str) -> bool:
    matched = (
        settings.WAKE_WORD in transcript.lower()
    )  # any(w.lower() in lower for w in settings.WAKE_WORDS)
    if matched:
        logger.info(f"[Pipeline]: Wake word detected in {transcript!r}")
    return matched


def _contains_stop_words(transcript: str) -> bool:
    lower = transcript.lower()
    matched = any(w.lower() in lower for w in settings.STOP_WORDS)
    if matched:
        logger.info(f"[Pipeline]: Stop word detected in {transcript!r}")
    return matched
