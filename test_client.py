import asyncio
import fractions

import sounddevice as sd
from aiohttp import ClientSession
from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.contrib.media import MediaStreamTrack
from av.audio.frame import AudioFrame
from loguru import logger

from app.core.config import settings

SAMPLE_RATE = settings.INPUT_SAMPLE_RATE
FRAME_DURATION = 0.02
BLOCK_SIZE = SAMPLE_RATE * FRAME_DURATION


class MicrophoneTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self.q_in = asyncio.Queue()

        def _input_cb(indata, frames, time, status):
            if status:
                logger.debug(status)
            self.q_in.put_nowait(indata.copy())
            # try:
            #     # moves queue interaction from pyaudio audio thread to asyncio thread, like push & return immediately (non-blocking exec)
            #     # fmi, sd callback runs in a separate real-time audio thread
            #     asyncio.get_event_loop().call_soon_threadsafe(
            #         self.q_in.put_nowait, indata.copy()
            #     )
            #
            # except asyncio.QueueFull:
            #     pass  # drop

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="int16",
            callback=_input_cb,
        )
        self.stream.start()

    async def recv(self):
        data = await self.q_in.get()  # get the frames pushed to queue via callback

        frame = AudioFrame.from_ndarray(data.T, format="s16", layout="mono")
        frame.sample_rate = SAMPLE_RATE
        frame.time_base = fractions.Fraction(1, SAMPLE_RATE)
        return frame


async def run():
    pc = RTCPeerConnection()

    # outgoing audio (client -> server)
    pc.addTrack(MicrophoneTrack())

    # incoming audio (server -> client)
    @pc.on("track")
    async def on_track(track):
        while True:
            frame = await track.recv()
            audio = frame.to_ndarray().T
            # audio = frame.to_ndarray().astype(np.float32) / 32767.0
            sd.play(audio, samplerate=settings.OUTPUT_SAMPLE_RATE)

    # signalling (client offer <-> server answer )
    # client set servers answer as remote desc and vice versa (server set client's offer as remote desc)
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    async with ClientSession() as session:
        async with session.post(
            f"{settings.SERVER_HOST}:{settings.SERVER_PORT}/offer",
            json={
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
            },
        ) as resp:
            response = await resp.json()

    answer = RTCSessionDescription(sdp=response["sdp"], type=response["type"])
    await pc.setRemoteDescription(answer)

    # after signalling done, bidirectional duplex connection initiated
    await asyncio.Event().wait()  # run forever


if __name__ == "__main__":
    asyncio.run(run())
