import queue

import sounddevice as sd
from loguru import logger
import numpy as np
from app.core.config import settings


class SpeakerPlayer:
    """Plays raw int16 PCM chunks from TTS via a RT-safe SimpleQueue."""

    def __init__(self, q: queue.Queue):
        self._q = q

        def _cb(outdata, frames, time_info, status):
            if status:
                logger.debug(f"[Speaker]: Status - {status}")
            try:
                chunk = self._q.get_nowait()
                logger.info(f"[Speaker]: {len(chunk)}, Frames{frames}")
                if len(chunk) != frames:
                    outdata.fill(0)
                else:
                    outdata[:] = chunk
            except queue.Empty:
                outdata.fill(0)

        self._stream = sd.OutputStream(
            samplerate=settings.OUTPUT_AUDIO_SAMPLE_RATE,
            channels=1,
            dtype=np.int16,
            blocksize=settings.OUTPUT_AUDIO_BLOCK_SIZE,
            callback=_cb,
        )
        
    def play(self, chunk: np.ndarray):
        self._stream.write(chunk)

    def start(self):
        self._stream.start()
        logger.info("[Speaker]: Started")

    def stop(self):
        if self._stream.active:
            self._stream.stop()
        self._stream.close()
        logger.info("[Speaker]: Stopped")
