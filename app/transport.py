import asyncio
import fractions

import av
import numpy as np
from aiortc.mediastreams import AudioStreamTrack

from app.core.config import settings


class AgentAudioTrack(AudioStreamTrack):
    """
    Outgoing audio track (server → client).

    Paces recv() to one 20 ms frame per real 20 ms and fills silence when
    the queue is empty, so the browser's jitter buffer sees a continuous
    RTP stream and never discards frames due to late arrival bursts.
    """

    def __init__(self, q: asyncio.Queue[bytes]):
        super().__init__()

        self.q = q
        self.buf = bytearray()
        self.sample_rate = settings.PIPELINE_OUTPUT_SAMPLE_RATE

        self._frame_duration_s = 0.020  # 20 ms
        self.samples = int(self.sample_rate * self._frame_duration_s)
        self.frame_bytes = self.samples * 2  # int16 → 2 bytes/sample

        self.pts = 0
        self._silence = bytes(self.frame_bytes)  # pre-built silenced pcm
        self._next_deadline: float | None = None

        # Set by recv() the first time it finds both the queue and buf empty
        # (i.e. all enqueued audio has been clocked out over RTP).
        # Pipeline awaits this after the TTS sentinel to know playback is truly
        # done, then clears it ready for the next utterance.
        self.playback_done = asyncio.Event()

    def flush(self):
        """Discard any buffered PCM"""
        self.buf.clear()
        self.playback_done.clear()

    async def recv(self) -> av.AudioFrame:
        loop = asyncio.get_running_loop()
        now = loop.time()

        # Lazy-init deadline to the moment the track is first used.
        if self._next_deadline is None:
            self._next_deadline = now

        wait = self._next_deadline - now
        if wait > 0:
            await asyncio.sleep(wait)
        # advance by one frame (no drift)
        self._next_deadline += self._frame_duration_s

        # drain everything queued since last frame
        try:
            while True:
                self.buf.extend(self.q.get_nowait())
        except asyncio.QueueEmpty:
            pass

        if len(self.buf) >= self.frame_bytes:
            pcm = bytes(self.buf[: self.frame_bytes])
            del self.buf[: self.frame_bytes]
            self.playback_done.clear()
        else:
            pcm = self._silence  # keep rtp stream alive
            self.playback_done.set()

        frame = av.AudioFrame.from_ndarray(
            np.frombuffer(pcm, dtype=np.int16).reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.sample_rate = self.sample_rate
        frame.pts = self.pts
        frame.time_base = fractions.Fraction(1, self.sample_rate)

        self.pts += self.samples

        return frame
