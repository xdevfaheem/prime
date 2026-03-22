import asyncio
from contextlib import asynccontextmanager
from typing import Set

import av
from aiortc import MediaStreamError, RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger

from app.core import log
from app.core.config import settings
from app.pipeline import AgentAudioTrack, AgentPipeline

# setting up logger
log.setup()

# active peer connections and tasks
pcs: Set[RTCPeerConnection] = set()
pls: Set[AgentPipeline] = set()
tasks: Set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan_func(app: FastAPI):
    """Application lifespan manager - handles startup and shutdown."""

    logger.info("Starting Up the WebRTC server")

    yield

    # close peer connections
    logger.info("Closing up Peer Connections")
    pc_coros = [pc.close() for pc in pcs]
    await asyncio.gather(*pc_coros)
    pcs.clear()
    logger.info("Peer Connections closed")

    # stop pipelines
    logger.info("Stopping Pipeline processes")
    pl_coros = [pl.stop() for pl in pls]
    await asyncio.gather(*pl_coros)
    pls.clear()
    logger.info("Pipeline processes stoppped")

    logger.info("Shutting Down the WebRTC server")
    logger.remove()


app = FastAPI(
    title="Prime",
    summary="PrimePA WebRTC signalling server",
    lifespan=lifespan_func,
)


@app.post("/offer", name="Signalling Endpoint")
async def signal(req: Request):
    """Handle incoming peer offer, create and respond with answer"""

    params = await req.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    # init connecion and add to set
    pc = RTCPeerConnection()
    pcs.add(pc)

    # outgoing audio (server -> client)
    audio_out_track = AgentAudioTrack()
    pc.addTrack(audio_out_track)

    # pipeline instantiation
    pl = AgentPipeline(audio_out_track)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"Connection state is {pc.connectionState}.")

        # start pipeline when connection establishes
        if pc.connectionState == "connected":
            await pl.start()
            pls.add(pl)

        if pc.connectionState in ("failed", "closed"):
            # stop pipiline and connection
            pls.discard(pl)
            pcs.discard(pc)

    # process incoming audio track from client
    @pc.on("track")
    async def on_track(track):
        logger.debug("Track Received on Server")

        @track.on("ended")
        async def on_track_end():
            logger.info("Track ended. Stopping pipeline...")
            await pl.stop()

        # resample from 48k (1920 (supposed to be 2, 960) frames) to 16k (320 frames) 20ms @ 16kHz
        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=settings.SARVAM_STT_SAMPLE_RATE,
        )

        try:
            while True:
                frame = await track.recv()
                for f in resampler.resample(frame):
                    pcm = f.to_ndarray()[0]  # (1, 320) -> (320,)
                    await pl.audio_in_q.put(pcm.tobytes())

        except MediaStreamError:
            logger.info("Track recv loop ended (client closed track)")

        except Exception as e:
            logger.exception(f"Unexpected error in track recv loop: {e}")
            raise

    # handle offer (set incoming offer as remote desc)
    await pc.setRemoteDescription(offer)

    # send answer (create answer for the requested offer and send it back)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return JSONResponse(
        {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
    )
