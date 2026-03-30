import asyncio
import re
from typing import AsyncGenerator

import litellm
from loguru import logger

from app.core.config import settings

# Drop unsupported parameters for providers
litellm.drop_params = True
# litellm._turn_on_debug()

_HAS_WORD_CHAR = re.compile(r"\w")

# Yield immediately on hard sentence-ending punctuation.
_HARD_BOUNDARY = re.compile(r"[.!?।…]+\s*$")

# Yield on softer clause boundaries only once the buffer is long enough —
# avoids splitting "Hello, how are you?" into two tiny TTS calls.
_SOFT_BOUNDARY = re.compile(r"[,;:\-–—]\s*$")
_SOFT_MIN_CHARS = 80  # don't split on commas until we have at least this many chars

# Safety valve: never let the buffer grow beyond this before forcing a flush.
_MAX_BUFFER_CHARS = 200


def _is_speakable(text: str) -> bool:
    """Return True only if the text has at least one word character."""
    return bool(_HAS_WORD_CHAR.search(text))


def _should_yield(buffer: str) -> bool:
    stripped = buffer.rstrip()
    if _HARD_BOUNDARY.search(stripped):
        return True
    if len(stripped) >= _SOFT_MIN_CHARS and _SOFT_BOUNDARY.search(stripped):
        return True
    return len(stripped) >= _MAX_BUFFER_CHARS


class LLM:
    def __init__(self, transcript_q: asyncio.Queue[str], barge_in: asyncio.Event):
        self.transcript_q = transcript_q
        self.barge_in = barge_in

        SYSTEM_PROMPT = """
You are a helpful voice assistant. Your role is to assist users with their questions.

Be professional but friendly. Have a natural and conversational with the user in the **same** language they are speaking in. You can use english words when saying english words, as-in code-mixing for clarity and correctness.

Your responses will be converted to speech. Write output that is easy to speak and easy to listen to.
**Strictly** Do not use any emojis, markdown, bullet points, asterisks, or any non-verbal symbols, whatsoever.
Use standard punctuation such as full stops and commas to ensure clear and natural speech.

Keep responses natural, brief, and conversational.
"""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        self.running = True

    async def stream(self) -> AsyncGenerator[str]:
        while self.running:
            assistant_msg = ""
            buffer = ""

            user_query = await self.transcript_q.get()
            self.messages.append({"role": "user", "content": user_query})

            response_stream = await litellm.acompletion(
                model=settings.LLM_ID,
                messages=self.messages,
                stream=True,
                api_key=settings.LLM_API_KEY,
                reasoning_effort="none",
            )

            async for stream in response_stream:
                # Stop generation if user interrupted
                if self.barge_in.is_set():
                    logger.info("[LLM]: Interrupted — stopping generation")
                    break

                chunk = stream["choices"][0]["delta"]["content"]
                if not chunk:
                    continue

                assistant_msg += chunk
                buffer += chunk

                if _should_yield(buffer):
                    yield buffer.strip()
                    buffer = ""

            # Yield any remaining buffer unless we were interrupted
            if buffer.strip() and _is_speakable(buffer) and not self.barge_in.is_set():
                yield buffer.strip()

            if not self.barge_in.is_set():
                yield None  # sentinel to flush TTS

            # Always save whatever was generated to maintain conversation context
            if assistant_msg:
                suffix = "... [Interrupted by user]" if self.barge_in.is_set() else ""
                self.messages.append(
                    {"role": "assistant", "content": assistant_msg.strip() + suffix}
                )
