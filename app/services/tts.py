import asyncio

from loguru import logger
from sarvamai import AsyncSarvamAI
from sarvamai.core.api_error import ApiError
from sarvamai.text_to_speech_streaming.socket_client import (
    AsyncTextToSpeechStreamingSocketClient,
    AudioOutput,
)

from app.core.config import settings

KEEPALIVE_INTERVAL = 20


class TTS:
    def __init__(self, response_q: asyncio.Queue[str | None]):
        self.client = AsyncSarvamAI(
            api_subscription_key=settings.SARVAM_API_KEY, timeout=120
        )
        self.text_q = response_q
        self.running = True

    async def _keepalive(self, ws: AsyncTextToSpeechStreamingSocketClient):
        """Send periodic pings to prevent the WS from timing out (~60s idle limit)."""
        try:
            while True:
                await asyncio.sleep(KEEPALIVE_INTERVAL)
                await ws.ping()
                logger.debug("[TTS]: Keepalive ping sent")
        except asyncio.CancelledError:
            pass  # normal on shutdown
        except Exception as e:
            logger.warning(f"[TTS]: Keepalive ping failed: {e}")
            # don't raise — the main recv loop will surface the real error

    async def run_tts_stream(self, ws: AsyncTextToSpeechStreamingSocketClient):

        while self.running:
            try:
                text_chunk = await self.text_q.get()

                if text_chunk is None:
                    logger.info("[TTS]: End of text stream. flushing...")
                    await ws.flush()
                    continue

                await ws.convert(text_chunk)

            except ApiError as e:
                logger.exception(f"[TTS]: Error. Code: {e.status_code}. Desc: {e.body}")
                raise

            except asyncio.CancelledError:
                raise

            except Exception as e:
                logger.error(f"[TTS]: Error sending text: {e}")
                raise

    async def stream(self):

        logger.info("[TTS]: Connecting to Sarvam Websocket...")

        text_sender_task = None
        keepalive_task = None
        sarvam_ws = None

        try:
            async with self.client.text_to_speech_streaming.connect(
                model="bulbul:v3-beta"
            ) as sarvam_ws:
                logger.info("[TTS]: Connected Successfully!")

                await sarvam_ws.configure(
                    target_language_code=settings.TARGET_LANG,
                    speaker="kabir",
                    pace=1.3,
                    speech_sample_rate=settings.SARVAM_TTS_SAMPLE_RATE,
                    output_audio_codec="linear16",  # uncompressed
                    enable_preprocessing=True,
                    min_buffer_size=35,
                    max_chunk_length=125,
                )
                logger.info("[TTS]: Configuration Sent")

                # init tts task
                text_sender_task = asyncio.create_task(self.run_tts_stream(sarvam_ws))
                text_sender_task.add_done_callback(
                    lambda t: (
                        logger.error(f"[TTS] sender error: {t.exception()}")
                        if not t.cancelled() and t.exception()
                        else None
                    )
                )
                keepalive_task = asyncio.create_task(self._keepalive(sarvam_ws))
                logger.info("[TTS]: Starting stream...")

                # Yield audio chunks as they arrive
                async for msg in sarvam_ws:
                    if isinstance(msg, AudioOutput):
                        yield msg.data.audio  # base encoded audio string

        except ApiError as e:
            logger.exception(f"[TTS]: Error. Code: {e.status_code}. Desc: {e.body}")
            raise

        except asyncio.CancelledError:
            raise

        except Exception as e:
            logger.error(f"[TTS]: Speech Synthesis Error. {e}")
            raise

        finally:
            # stop tts stream loop
            self.running = False

            if keepalive_task is not None and not keepalive_task.done():
                keepalive_task.cancel()
                try:
                    await keepalive_task
                except asyncio.CancelledError:
                    pass

            if text_sender_task is not None and not text_sender_task.done():
                text_sender_task.cancel()
                try:
                    await text_sender_task
                except asyncio.CancelledError:
                    pass

            if sarvam_ws is not None:
                # close ws connnection manually, rather terminating on completion event
                try:
                    if (
                        hasattr(sarvam_ws, "_websocket")
                        and not sarvam_ws._websocket.closed
                    ):
                        await sarvam_ws._websocket.close()
                        logger.info("[TTS]: Sarvam WebSocket connection closed.")
                except Exception:
                    pass
