import asyncio

from loguru import logger
from sarvamai import AsyncSarvamAI
from sarvamai.text_to_speech_streaming.socket_client import (
    AsyncTextToSpeechStreamingSocketClient,
    AudioOutput,
)

from app.core.config import settings


class TTS:
    def __init__(self, q: asyncio.Queue):
        self.client = AsyncSarvamAI(api_subscription_key=settings.SARVAM_API_KEY)
        self.text_q = q
        self.running = True

    async def run_tts_stream(self, ws: AsyncTextToSpeechStreamingSocketClient):

        while self.running:
            try:
                text_chunk = await self.text_q.get()
                if text_chunk is None:
                    logger.info("[TTS]: End of text stream. flushing...")
                    await ws.flush()
                    break

                await ws.convert(text_chunk)

            except Exception as e:
                logger.error(f"[TTS]: Error sending audio: {e}")

    async def stream(self):

        logger.info("[TTS]: Connecting to Sarvam Websocket...")

        try:
            async with self.client.text_to_speech_streaming.connect(
                model="bulbul:v3-beta"
            ) as sarvam_ws:
                logger.info("[TTS]: Connected Successfully!")

                await sarvam_ws.configure(
                    target_language_code=settings.TARGET_LANG,
                    speaker="neha",
                    pace=1.3,
                    speech_sample_rate=settings.OUTPUT_SAMPLE_RATE,
                    output_audio_codec="linear16",  # uncompressed
                    enable_preprocessing=True,
                    min_buffer_size=40,
                    max_chunk_length=125,
                )
                logger.info("[TTS]: Configurateion Sent")

                # init task
                text_sender_task = asyncio.create_task(self.run_tts_stream(sarvam_ws))

                # Yield audio chunks as they arrive
                async for msg in sarvam_ws:
                    if isinstance(msg, AudioOutput):
                        yield msg.data.audio  # base encoded audio string

        except Exception as e:
            logger.error(f"[TTS]: Speech Syncthesis Error. {e}")
            raise

        finally:
            # Clean up text sender task
            self.running = False

            # close ws connnection manually, rather terminating on completion event
            if hasattr(sarvam_ws, "_websocket") and not sarvam_ws._websocket.closed:
                await sarvam_ws._websocket.close()
                logger.info("[TTS]: Sarvam WebSocket connection closed.")

            if not text_sender_task.done():
                text_sender_task.cancel()
                try:
                    await text_sender_task
                except asyncio.CancelledError:
                    pass
