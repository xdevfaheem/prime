import asyncio
import fractions
import queue
import signal

import numpy as np
import sounddevice as sd
from aiohttp import ClientSession
from aiortc import (
    AudioStreamTrack,
    MediaStreamError,
    RTCPeerConnection,
    RTCSessionDescription,
)
from av.audio.frame import AudioFrame
from loguru import logger

SERVER_URL = "http://127.0.0.1:8000/offer"
SAMPLE_RATE = 48_000
FRAME_SAMPLES = SAMPLE_RATE * 20 // 1000  # 960


class AudioIO:
    """Full-duplex sounddevice stream. Mic frames go into mic_q; speaker
    pulls from an internal SimpleQueue via push()."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self.mic_q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=600)
        self.speaker_q: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()

        self._stream = sd.Stream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=FRAME_SAMPLES,
            dtype="int16",
            callback=self._cb,
        )

    def _cb(self, indata: np.ndarray, outdata: np.ndarray, frames: int, time, status):
        if status:
            logger.debug(f"[AudioIO] {status}")

        self._loop.call_soon_threadsafe(self._push_mic, indata.copy())

        try:
            outdata[:] = self.speaker_q.get_nowait()
        except queue.Empty:
            outdata.fill(0)

    def _push_mic(self, data: np.ndarray):
        try:
            self.mic_q.put_nowait(data)
        except asyncio.QueueFull:
            logger.warning("[AudioIO] Mic queue overflow, dropping frame")

    def push_speaker(self, audio: np.ndarray):
        """Push a (N,) int16 array. Safe to call from asyncio thread."""
        self.speaker_q.put(audio.reshape(-1, 1))

    def start(self):
        self._stream.start()
        logger.info("[AudioIO] Started")

    def stop(self):
        self._stream.stop()
        self._stream.close()
        logger.info("[AudioIO] Stopped")


class MicrophoneTrack(AudioStreamTrack):
    kind = "audio"

    def __init__(self, audio: AudioIO):
        super().__init__()
        self._audio = audio
        self._samples_sent = 0

    async def recv(self) -> AudioFrame:
        data = await self._audio.mic_q.get()  # (FRAME_SAMPLES, 1) int16

        frame = AudioFrame.from_ndarray(data.T, format="s16", layout="mono")
        frame.sample_rate = SAMPLE_RATE
        frame.time_base = fractions.Fraction(1, SAMPLE_RATE)
        frame.pts = self._samples_sent
        self._samples_sent += data.shape[0]
        return frame


def frame_to_int16(frame: AudioFrame) -> np.ndarray:
    audio = frame.to_ndarray().mean(axis=1, keepdims=True).astype(np.int16)
    logger.info(f"{audio.dtype, audio.shape, audio.size}")
    if frame.format.name in ("fltp", "flt"):
        return (audio * 32767).clip(-32768, 32767).astype(np.int16)
    return audio.astype(np.int16)


async def run():
    loop = asyncio.get_running_loop()
    pc = RTCPeerConnection()

    audio = AudioIO(loop)
    mic_track = MicrophoneTrack(audio)
    pc.addTrack(mic_track)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"Connection state: {pc.connectionState}")
        if pc.connectionState == "connected":
            audio.start()

        elif pc.connectionState in ("failed", "closed"):
            await pc.close()

    @pc.on("track")
    async def on_track(track):
        logger.info(f"Received track: {track.kind}")

        @track.on("ended")
        async def on_ended():
            logger.info("Track ended. Stopping Mic & Speaker...")
            audio.stop()

        try:
            while True:
                frame = await track.recv()
                audio_array = frame.to_ndarray()
                audio_array = (
                    audio_array.reshape(-1, 2)
                    .mean(axis=1, keepdims=True)
                    .astype(np.int16)
                )
                audio.push_speaker(audio_array)

        except MediaStreamError:
            logger.info("Track recv ended")

        except Exception:
            logger.exception("Error in track recv loop")
            raise

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    async with ClientSession() as session:
        async with session.post(
            SERVER_URL,
            json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
        ) as resp:
            resp.raise_for_status()
            answer = await resp.json()

    await pc.setRemoteDescription(RTCSessionDescription(**answer))

    logger.info("Signalling complete")
    for t in pc.getTransceivers():
        logger.info(f"Transceiver: {t.direction} / {t.currentDirection}")

    shutdown = asyncio.Event()
    loop.add_signal_handler(signal.SIGINT, shutdown.set)
    loop.add_signal_handler(signal.SIGTERM, shutdown.set)

    try:
        await shutdown.wait()
    finally:
        logger.info("Shutting down...")
        mic_track.stop()
        audio.stop()
        await pc.close()


if __name__ == "__main__":
    asyncio.run(run())
