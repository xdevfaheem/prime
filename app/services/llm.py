import asyncio
import re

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
    if len(stripped) >= _MAX_BUFFER_CHARS:
        return True
    return False


class LLM:
    def __init__(self, transcript_q: asyncio.Queue[str]):
        self.transcript_q = transcript_q

        SYSTEM_PROMPT = """
You are a helpful voice assistant. Your role is to assist users with their questions.

Be professional but friendly. Have a natural and conversational with the user in the **same** indic language they are speaking in. You can use english words when saying english words, as-in code-mixing for clarity and correctness.

Your responses will be converted to speech. Write output that is easy to speak and easy to listen to.
**Strictly** Do not use any emojis, markdown, bullet points, asterisks, or any non-verbal symbols, whatsoever.
Use standard punctuation such as full stops and commas to ensure clear and natural speech.

Keep responses natural, brief, and conversational.
"""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        self.running = True

    async def stream(self):

        while self.running:
            assistant_msg = ""
            buffer = ""
            try:
                user_query = await self.transcript_q.get()
                logger.debug(f"On LLM: {user_query}")

                self.messages.append({"role": "user", "content": user_query})

                response_stream = await litellm.acompletion(
                    model=settings.LLM_ID,
                    messages=self.messages,
                    stream=True,
                    api_key=settings.LLM_API_KEY,
                    reasoning_effort="none",
                )
                async for stream in response_stream:

                    chunk = stream["choices"][0]["delta"]["content"]
                    if not chunk:
                        continue

                    assistant_msg += chunk
                    buffer += chunk

                    if _should_yield(buffer):
                        text = buffer.strip()
                        buffer = ""
                        yield text
                        # if _is_speakable(text.strip()):
                        #     yield text
                        # else:
                        #     logger.debug(
                        #         f"[LLM]: Skipping non-speakable chunk: {text!r}"
                        #     )

                if buffer.strip():
                    text = buffer.strip()
                    if _is_speakable(text):
                        yield text
                    else:
                        logger.debug(f"[LLM]: Skipping non-speakable tail: {text!r}")

                yield None  # sentinel to flush tts

            except Exception as e:
                logger.error(f"[LLM]: Error while generating response. {e} ")
                raise

            finally:
                # if self.interrupt_event.is_set() and assistant_msg:
                #     logger.debug("[LLM]: Interruption occured")
                #     assistant_msg += "... Interrupted by User."

                if assistant_msg:
                    self.messages.append(
                        {"role": "assistant", "content": assistant_msg.strip()}
                    )
