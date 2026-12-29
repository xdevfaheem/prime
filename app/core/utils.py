import asyncio
import contextlib
import re
import traceback

import yaml
from loguru import logger

_HAS_WORD = re.compile(r"\w")
_HARD = re.compile(r"[.!?।…]+\s+")
_SOFT = re.compile(r"[,;:\-–—]\s+")
_MARKDOWN_RE = re.compile(r"[*_`#~>|]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U00002600-\U000027bf"
    "\U0000fe00-\U0000fe0f"
    "\U0000200d"
    "]+"
)
_HARD_MIN = 20
_SOFT_MIN = 60
_MAX_BUF = 160
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_frontmatter(text: str) -> dict:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}
    try:
        return yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        return {}


def clean_for_tts(text: str) -> str:
    """Strip markdown formatting and emoji so TTS speaks cleanly."""
    text = _EMOJI_RE.sub("", text)
    text = _MARKDOWN_RE.sub("", text)
    return " ".join(text.split())


def pop_stream_chunk(
    buf: str, *, final: bool = False, min_hard: int = _HARD_MIN
) -> tuple[str | None, str]:
    """Pop the next speakable chunk from a streaming LLM buffer."""
    if not buf:
        return None, ""

    if final:
        cleaned = clean_for_tts(buf)
        return (cleaned if _HAS_WORD.search(cleaned) else None), ""

    cut = next(
        (
            m.end()
            for pattern, min_len in ((_HARD, min_hard), (_SOFT, _SOFT_MIN))
            for m in pattern.finditer(buf)
            if m.end() >= min_len
        ),
        None,
    )
    if cut is None and len(buf) >= _MAX_BUF:
        sp = buf.rfind(" ", 0, _MAX_BUF)
        cut = sp + 1 if sp > 0 else _MAX_BUF

    if cut is None:
        return None, buf

    head = clean_for_tts(buf[:cut])
    rest = buf[cut:]
    if not _HAS_WORD.search(head):
        return None, rest
    return head, rest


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
