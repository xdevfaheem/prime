import asyncio
import threading

import pyaudio
from loguru import logger

from app.core.config import settings

PYAUDIO_FORMAT = pyaudio.paInt16


class MicrophoneRecorder:
    """Captures mic audio and feeds raw PCM bytes into audio_in_q."""

    def __init__(self, q: asyncio.Queue):
        self._q = q
        self._loop: asyncio.AbstractEventLoop | None = None  # set at start()
        self._pa = pyaudio.PyAudio()
        self._stream = None
        self._thread = None
        self._running = False

    def _record_thread(self):
        self._stream = self._pa.open(
            format=PYAUDIO_FORMAT,
            channels=1,
            rate=settings.INPUT_AUDIO_SAMPLE_RATE,
            input=True,
            frames_per_buffer=settings.INPUT_AUDIO_BLOCK_SIZE,
        )
        logger.info("[Mic]: Stream opened")

        while self._running:
            try:
                data = self._stream.read(
                    settings.INPUT_AUDIO_BLOCK_SIZE,
                    exception_on_overflow=False,  # drop frames silently on overflow
                )
                self._loop.call_soon_threadsafe(self._push, data)
            except Exception as e:
                logger.error(f"[Mic]: Read error: {e}")
                break

        self._stream.stop_stream()
        self._stream.close()

    def _push(self, data: bytes):
        try:
            self._q.put_nowait(data)
        except asyncio.QueueFull:
            logger.warning("[Mic]: Queue overflow — dropping frame")

    def start(self):
        # Must be called from within the running coroutine so the loop is live
        self._loop = asyncio.get_running_loop()
        self._running = True
        self._thread = threading.Thread(
            target=self._record_thread, daemon=True, name="mic-recorder"
        )
        self._thread.start()
        logger.info("[Mic]: Started")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        self._pa.terminate()
        logger.info("[Mic]: Stopped")
