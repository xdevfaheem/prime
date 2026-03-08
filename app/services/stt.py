import asyncio

from loguru import logger
from sarvamai import AsyncSarvamAI
from sarvamai.speech_to_text_streaming.socket_client import (
    AsyncSpeechToTextStreamingSocketClient,
)

from app.core.config import settings


class STT:
    def __init__(self, in_q: asyncio.Queue):
        self.client = AsyncSarvamAI(api_subscription_key=settings.SARVAM_API_KEY)
        self.audio_in_q = in_q
        self.audio_codec = "audio/wav"
        self.running = True

    async def run_stt_stream(self, ws: AsyncSpeechToTextStreamingSocketClient):

        while self.running:
            try:
                audio_chunk = await self.audio_in_q.get()

                if audio_chunk is None:
                    logger.info("[STT]: End of audio stream. flushing...")
                    await ws.flush()
                    break

                await ws.transcribe(
                    audio_chunk, self.audio_codec, settings.INPUT_SAMPLE_RATE
                )

            except Exception as e:
                logger.error(f"[STT]: Error sending audio: {e}")

    async def stream(self):

        logger.info("[STT]: Connecting to Sarvam Websocket...")

        try:
            async with self.client.speech_to_text_streaming.connect(
                model="saaras:v3",
                mode="translit",
                language_code=settings.SOURCE_LANG,
                vad_signals=True,
                high_vad_sensitivity=True,
                flush_signal=True,
            ) as sarvam_ws:
                # TODO: had to implement a keepalive mechanism, to prevent connection from dropping on idle.
                logger.info("[STT]: Connected Successfully!")

                # start task
                audio_sender_task = asyncio.create_task(self.run_stt_stream(sarvam_ws))

                # yield transcribe response as they arrive
                async for msg in sarvam_ws:
                    yield msg

        except Exception as e:
            logger.error(f"[STT]: Transcription Error. {e}")
            raise

        finally:
            # stop audio sender task
            self.running = False

            if hasattr(sarvam_ws, "_websocket") and not sarvam_ws._websocket.closed:
                await sarvam_ws._websocket.close()
                logger.info("[STT]: Sarvam WebSocket connection closed.")

            if not audio_sender_task.done():
                audio_sender_task.cancel()
                try:
                    await audio_sender_task
                except asyncio.CancelledError:
                    pass
