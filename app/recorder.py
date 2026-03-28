import asyncio

import numpy as np
import sounddevice as sd
from loguru import logger

from app.core.config import settings


class MicrophoneRecorder:
    """Captures mic audio and feeds raw PCM bytes into audio_in_q."""

    def __init__(self, q: asyncio.Queue):
        self._q = q
        self._loop = asyncio.get_event_loop()

        def _cb(indata, frames, time_info, status):
            if status:
                logger.debug(f"[Mic]: {status}")
            self._loop.call_soon_threadsafe(self._push, indata.copy())

        self._stream = sd.InputStream(
            samplerate=settings.INPUT_AUDIO_SAMPLE_RATE,
            channels=1,
            dtype=np.int16,
            blocksize=2048,
            callback=_cb,
        )

    def _push(self, data: np.ndarray):
        try:
            # audio array is already is mono channeled, np.int16 dtyped, correct sample rate, already perfect - 16-bit pcm
            audio_bytes = data.tobytes()
            self._q.put_nowait(audio_bytes)
        except asyncio.QueueFull:
            logger.warning("[Mic]: Queue overflow — dropping frame")

    def start(self):
        self._stream.start()
        logger.info("[Mic]: Started")

    def stop(self):
        if self._stream.active:
            self._stream.stop()
        self._stream.close()
        logger.info("[Mic]: Stopped")
