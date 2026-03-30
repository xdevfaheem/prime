import queue
import threading

import pyaudio
from loguru import logger
import asyncio
from app.core.config import settings

PYAUDIO_FORMAT = pyaudio.paInt16


class SpeakerPlayer:
    """Plays raw int16 PCM chunks from TTS via a thread-safe queue."""

    def __init__(self, q: asyncio.Queue):
        self._q = q
        self._pa = pyaudio.PyAudio()
        self._stream = None
        self._thread = None
        self._running = False

    def _play_thread(self):
        self._stream = self._pa.open(
            format=PYAUDIO_FORMAT,
            channels=1,
            rate=settings.OUTPUT_AUDIO_SAMPLE_RATE,
            output=True,
        )
        logger.info("[Speaker]: Stream opened")

        while self._running:
            try:
                chunk = self._q.get_nowait()
                if chunk is None:
                    continue
                self._stream.write(chunk)

            except asyncio.QueueEmpty:
                continue

            except Exception as e:
                logger.error(f"[Speaker]: Write error: {e}")
                break

        self._stream.stop_stream()
        self._stream.close()

    def start(self):
        self._running = True
        self._thread = threading.Thread(
            target=self._play_thread, daemon=True, name="speaker-player"
        )
        self._thread.start()
        logger.info("[Speaker]: Started")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        self._pa.terminate()
        logger.info("[Speaker]: Stopped")
