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

WEBRTC_SAMPLE_RATE = 48000
WEBRTC_FRAME_DURATION = 0.02
WEBRTC_BLOCK_SIZE = int(WEBRTC_SAMPLE_RATE * WEBRTC_FRAME_DURATION)
SERVER_URL = "http://127.0.0.1:5555/offer"

class SpeakerPlayer:
    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop

        # SimpleQueue is thread-safe — safe to call get_nowait() from the
        # sounddevice RT callback thread without touching the asyncio event loop
        self.q = queue.SimpleQueue()

        def _output_cb(outdata, frames, time_info, status):
            if status:
                logger.debug(status)

            try:
                data = self.q.get_nowait()
                if data.shape[0] != frames:
                    logger.warning(
                        f"Shape mismatch: got {data.shape[0]} frames, expected {frames}"
                    )
                    outdata.fill(0)
                else:
                    outdata[:] = data
            except queue.Empty:
                outdata.fill(0)

        self.stream = sd.OutputStream(
            samplerate=WEBRTC_SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=WEBRTC_BLOCK_SIZE,
            callback=_output_cb,
        )

    def start(self):
        self.stream.start()

    def stop(self):
        if self.stream.active:
            self.stream.stop()
        self.stream.close()

    def push(self, audio):
        # push() is called from asyncio thread — SimpleQueue.put() is safe from any thread
        self.q.put(audio)


class MicrophoneTrack(AudioStreamTrack):
    kind = "audio"

    def __init__(self, loop: asyncio.AbstractEventLoop):
        super().__init__()
        self.q_in = asyncio.Queue(maxsize=600)
        self.loop = loop

        self.total_frame = 0
        self.samples_sent = 0

        def _input_cb(indata, frames, time_info, status):
            if status:
                logger.debug(status)

            self.loop.call_soon_threadsafe(self._push_audio, indata.copy())

        self.stream = sd.InputStream(
            samplerate=WEBRTC_SAMPLE_RATE,
            channels=1,
            blocksize=WEBRTC_BLOCK_SIZE,
            dtype="int16",
            callback=_input_cb,
        )

    def start(self):
        self.stream.start()

    def _push_audio(self, data):
        # moves queue interaction from pyaudio audio thread to asyncio thread, like push & return immediately (non-blocking exec)
        # fmi, sd callback runs in a separate real-time audio thread
        try:
            self.q_in.put_nowait(data)
        except asyncio.QueueFull:
            logger.warning("Mic queue overflow")

    async def recv(self):
        data = await self.q_in.get()  # get the frames pushed to queue via callback

        frame = AudioFrame.from_ndarray(data.T, format="s16", layout="mono")
        frame.sample_rate = WEBRTC_SAMPLE_RATE
        frame.time_base = fractions.Fraction(1, WEBRTC_SAMPLE_RATE)
        frame.pts = self.samples_sent

        self.samples_sent += data.shape[0]

        return frame

    def stop(self):
        super().stop()
        if self.stream.active:
            self.stream.stop()
        self.stream.close()


async def run():
    loop = asyncio.get_running_loop()
    pc = RTCPeerConnection()

    # mic recorder track outgoing audio (client -> server)
    mic_track = MicrophoneTrack(loop)
    pc.addTrack(mic_track)

    # audio player
    speaker = SpeakerPlayer(loop)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"Connection state is {pc.connectionState}.")

        if pc.connectionState == "connected":
            mic_track.start()
            speaker.start()

        elif pc.connectionState == "failed":
            await pc.close()

    @pc.on("track")
    async def on_track(track):
        logger.debug("Track Received on Client")

        @track.on("ended")
        async def on_track_end():
            logger.info("Track ended. Stopping Mic & Speaker...")
            mic_track.stop()
            speaker.stop()

        try:
            while True:
                frame = await track.recv()
                # logger.info(f"frame: samples={frame.samples}, rate={frame.sample_rate}, fmt={frame.format.name}, layout={frame.layout.name}, pts={frame.pts}, tb={frame.time_base}")
                audio = frame.to_ndarray()
                audio = audio.astype(np.int32).reshape(-1, 2)  # 960, 2
                audio = audio.mean(axis=1, keepdims=True).astype(
                    np.int16
                )  # (960, 1) mono
                speaker.push(audio)

        except MediaStreamError:
            logger.info("Track recv loop ended (client closed track)")

        except Exception as e:
            logger.exception(f"Unexpected error in track recv loop: {e}")
            raise

    # signalling (client offer <-> server answer )
    # client set servers answer as remote desc and vice versa (server set client's offer as remote desc)
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    async with ClientSession() as session:
        async with session.post(
            SERVER_URL,
            json={
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
            },
        ) as resp:
            response = await resp.json()

    answer = RTCSessionDescription(sdp=response["sdp"], type=response["type"])
    await pc.setRemoteDescription(answer)

    for t in pc.getTransceivers():
        logger.info(f"Transceiver: {t.direction} {t.currentDirection}")

    shutdown = asyncio.Event()

    loop.add_signal_handler(signal.SIGINT, shutdown.set)
    loop.add_signal_handler(signal.SIGTERM, shutdown.set)

    try:
        await shutdown.wait()
    finally:
        await pc.close()


if __name__ == "__main__":
    asyncio.run(run())
