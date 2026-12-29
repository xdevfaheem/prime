import asyncio
from collections.abc import AsyncGenerator

from gnani.stt import (
    PRISMA_V3_MODEL,
    GnaniSTTStreamClient,
    StreamClosedError,
    StreamConnectedEvent,
    StreamErrorEvent,
    StreamProcessingEvent,
    StreamTranscriptEvent,
)
from loguru import logger

from app.core.config import settings
from app.core.utils import cancel_task


class STT:
    def __init__(self, q: asyncio.Queue[bytes]):
        self.q = q

    async def _send_audio(self, client: GnaniSTTStreamClient):
        while True:
            chunk = await self.q.get()
            try:
                await client.send_audio(chunk)
            except StreamClosedError:
                return
            except Exception as e:
                logger.warning(f"[STT]: Send error: {e}")
                return

    async def stream(self) -> AsyncGenerator[str, None]:
        backoff = 1.0
        while True:
            sender_task = None
            logger.info("[STT]: Connecting...")
            try:
                async with GnaniSTTStreamClient(
                    api_key=settings.GNANI_API_KEY,
                    language_code=settings.SOURCE_LANG,
                    model=PRISMA_V3_MODEL,
                    sample_rate=settings.PIPELINE_INPUT_SAMPLE_RATE,
                    min_silence_ms=150,
                    min_speech_ms=80,
                    min_segment_ms=150,
                    idle_timeout_sec=300,
                ) as client:
                    logger.info("[STT]: Connected")
                    backoff = 1.0
                    sender_task = asyncio.create_task(self._send_audio(client))

                    async for event in client:
                        if isinstance(event, StreamConnectedEvent):
                            logger.info(
                                f"[STT]: Ready — sample_rate={event.sample_rate}, "
                                f"chunk_size={event.chunk_size}"
                            )
                        elif isinstance(event, StreamProcessingEvent):
                            logger.debug("[STT]: Processing speech segment...")
                        elif isinstance(event, StreamTranscriptEvent):
                            yield event.text
                        elif isinstance(event, StreamErrorEvent):
                            logger.error(f"[STT]: Server error: {event.message}")
                            break
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"[STT]: Connection error: {e}")
            finally:
                await cancel_task(sender_task)
                logger.info("[STT]: Connection closed.")

            logger.info(f"[STT]: Reconnecting in {backoff:.1f}s...")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 5.0)
