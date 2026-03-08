import asyncio

import litellm
from loguru import logger

from app.core.config import settings


class LLM:
    def __init__(self, transcript_q: asyncio.Queue):
        self.transcript_q = transcript_q
        self.interrupt_event = asyncio.Event()  # to stop generation on barge-in

        SYSTEM_PROMPT = "You are a helpful assistant"
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        self.running = True

    async def stream(self):

        while self.running:
            assistant_msg = ""
            buffer = ""
            try:
                user_query = await self.transcript_q.get()
                self.messages.append({"role": "user", "content": user_query})

                async for stream in await litellm.acompletion(
                    model=settings.LLM_ID,
                    messages=self.messages,
                    temperature=1.0,
                    top_k=1.0,
                    modalities=["text"],
                    stream=True,
                    api_key=settings.LLM_API_KEY,
                ):
                    if self.interrupt_event.is_set():
                        break

                    chunk = stream["choices"][0]["delta"]["content"]

                    if not chunk.strip():
                        continue

                    assistant_msg += chunk
                    buffer += chunk

                    # only yeild on sentence boundaries, simple implementation for now
                    if buffer.endswith((".", "!", "?", "।")):
                        yield buffer
                        buffer = ""

            except Exception as e:
                logger.error(f"[LLM]: Error while generating response. {e} ")
                raise

            finally:
                if self.interrupt_event.is_set() and assistant_msg:
                    assistant_msg += "... Interrupted by User."

                if assistant_msg:
                    self.messages.append(
                        {"role": "assistant", "content": assistant_msg}
                    )
                yield None  # sentinel to flush tts
