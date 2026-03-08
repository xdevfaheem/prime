import asyncio

import litellm
from loguru import logger

from app.core.config import settings


class LLM:
    def __init__(self, transcript_q: asyncio.Queue):
        self.transcript_q = transcript_q

        SYSTEM_PROMPT = "You are a helpful assistant"
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        self.running = True

    async def stream(self):

        while self.running:
            try:
                user_query = await self.transcript_q.get()

                self.messages.append({"role": "user", "content": user_query})
                assistant_msg = ""

                async for stream in await litellm.acompletion(
                    model=settings.LLM_ID,
                    messages=self.messages,
                    temperature=1.0,
                    top_k=1.0,
                    modalities=["text"],
                    stream=True,
                    api_key=settings.LLM_API_KEY,
                ):
                    chunk = stream["choices"][0]["delta"]["content"]
                    assistant_msg += chunk
                    # TODO: implement mechanism to only yield on sentence boundary
                    yield chunk

            except Exception as e:
                logger.error(f"[LLM]: Error while generating response. {e} ")
                raise

            finally:
                self.messages.append({"role": "assistant", "content": assistant_msg})
