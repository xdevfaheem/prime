import asyncio
import base64
from typing import AsyncGenerator

from loguru import logger
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.speech_to_text_streaming.socket_client import (
    AsyncSpeechToTextStreamingSocketClient,
)
from sarvamai.types.speech_to_text_streaming_response import (
    SpeechToTextStreamingResponse,
)

from app.core.config import settings


class STT:
    def __init__(self, in_q: asyncio.Queue[bytes | None]):
        self.client = AsyncSarvamAI(
            api_subscription_key=settings.SARVAM_API_KEY, timeout=120
        )
        self.audio_in_q = in_q
        self.running = True

    async def run_stt_stream(self, ws: AsyncSpeechToTextStreamingSocketClient):

        while self.running:
            try:
                audio_byte_chunk = await self.audio_in_q.get()

                if audio_byte_chunk is None:
                    logger.info("[STT]: End of audio stream. flushing...")
                    await ws.flush()
                    continue

                b64_audio_chunk = base64.b64encode(audio_byte_chunk).decode("utf-8")
                await ws.transcribe(
                    audio=b64_audio_chunk, sample_rate=settings.SARVAM_STT_SAMPLE_RATE
                )

            except ApiError as e:
                logger.exception(f"[STT]: Error. Code: {e.status_code}. Desc: {e.body}")
                raise

            except Exception as e:
                logger.exception(f"[STT]: Error sending audio: {e}")
                raise

    async def stream(self) -> AsyncGenerator[SpeechToTextStreamingResponse]:

        logger.info("[STT]: Connecting to Sarvam Websocket...")

        audio_sender_task = None
        sarvam_ws = None

        try:
            async with self.client.speech_to_text_streaming.connect(
                model="saaras:v3",
                mode="codemix",
                language_code=settings.SOURCE_LANG,
                vad_signals=True,
                sample_rate=str(settings.SARVAM_STT_SAMPLE_RATE),
                high_vad_sensitivity=True,
                input_audio_codec="pcm_s16le",
                flush_signal=True,
            ) as sarvam_ws:
                logger.info("[STT]: Connected Successfully!")

                # init stt sender task
                logger.info("[STT]: Starting stream...")
                audio_sender_task = asyncio.create_task(self.run_stt_stream(sarvam_ws))
                audio_sender_task.add_done_callback(
                    lambda t: (
                        logger.error(f"[STT] sender error: {t.exception()}")
                        if not t.cancelled() and t.exception()
                        else None
                    )
                )
                # yield transcription messages as they arrive from Sarvam
                async for msg in sarvam_ws:
                    yield msg

        except ApiError as e:
            logger.exception(f"[STT]: Error. Code: {e.status_code}. Desc: {e.body}")
            raise

        except Exception as e:
            logger.exception(f"[STT]: Transcription Error: {e}")
            raise

        finally:
            self.running = False

            # Close the underlying websocket if still open
            if sarvam_ws is not None:
                try:
                    if (
                        hasattr(sarvam_ws, "_websocket")
                        and not sarvam_ws._websocket.closed
                    ):
                        await sarvam_ws._websocket.close()
                        logger.info("[STT]: Sarvam WebSocket connection closed.")
                except Exception:
                    pass

            # Cancel sender task if still running
            if audio_sender_task is not None and not audio_sender_task.done():
                audio_sender_task.cancel()
                try:
                    await audio_sender_task
                except asyncio.CancelledError:
                    pass
