import asyncio
import base64

from loguru import logger
from sarvamai import AsyncSarvamAI
from sarvamai.speech_to_text_streaming.socket_client import (
    AsyncSpeechToTextStreamingSocketClient,
)

from app.core.config import settings
from app.core.utils import cancel_task
from app.services.enhancer import SpeechEnhancer


class STT:
    def __init__(self, in_q: asyncio.Queue):
        self.client = AsyncSarvamAI(api_subscription_key=settings.SARVAM_API_KEY)
        self.speech_enhancer = SpeechEnhancer(
            settings.INPUT_AUDIO_SAMPLE_RATE, settings.INPUT_AUDIO_NUM_FRAMES
        )
        self.audio_in_q = in_q
        self.audio_codec = "audio/wav"
        self.running: bool = True
        self.last_vad_signal: bool = False

    async def _send_audio(self, ws: AsyncSpeechToTextStreamingSocketClient):

        while self.running:
            chunk = await self.audio_in_q.get()
            if chunk is None:
                await ws.flush()
                logger.info("[STT]: Sent finalize signal")
                break

            enhnaced_chunk = await self.speech_enhancer.enhance(chunk)
            # enhnaced_chunk, vad_signal = await self.speech_enhancer.process(chunk)
            # if vad_signal != self.last_vad_signal:
            #     self.last_vad_signal = vad_signal
            #     logger.info(f"[Enhancer]: {'Speech Started' if vad_signal else 'Speech Ended'}")
            b64_audio_chunk = base64.b64encode(enhnaced_chunk).decode("utf-8")
            try:
                await ws.transcribe(
                    b64_audio_chunk, self.audio_codec, settings.INPUT_AUDIO_SAMPLE_RATE
                )
            except Exception:  # catches ConnectionClosedOk on shutdown
                pass

    async def stream(self):
        await self.speech_enhancer.load()
        logger.info("[STT]: Connecting...")

        try:
            async with self.client.speech_to_text_streaming.connect(
                model="saaras:v3",
                mode="codemix",
                language_code=settings.SOURCE_LANG,
                vad_signals=True,
                high_vad_sensitivity=False,
                flush_signal=True,
                sample_rate=str(settings.INPUT_AUDIO_SAMPLE_RATE),
            ) as sarvam_ws:
                # TODO: had to implement a keepalive mechanism, to prevent connection from dropping on idle.

                logger.info("[STT]: Connected")
                sender_task = asyncio.create_task(self._send_audio(sarvam_ws))

                async for msg in sarvam_ws:
                    yield msg

        finally:
            # stop audio sender task
            self.running = False

            if hasattr(sarvam_ws, "_websocket") and not sarvam_ws._websocket.closed:
                await sarvam_ws._websocket.close()
                logger.info("[STT]: Sarvam WebSocket connection closed.")

            await cancel_task(sender_task)
