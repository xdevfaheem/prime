import asyncio
import base64
from contextlib import asynccontextmanager

from aiortc import RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger

from app.core import log
from app.pipeline import AgentAudioTrack, AgentPipeline

# setting up logger
log.setup()

# active peer connections and tasks
pcs = set()
tasks = set()


@asynccontextmanager
async def lifespan_func(app: FastAPI):
    """Application lifespan manager - handles startup and shutdown."""

    logger.info("Starting Up the WebRTC server")
    yield
    logger.info("Shutting Down the WebRTC server")
    logger.remove()

    # close peer connections
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()


app = FastAPI(
    title="Prime",
    summary="PrimePA WebRTC signalling server",
    lifespan=lifespan_func,
)


@app.post("/offer", name="Signalling Endpoint")
async def signal(req: Request):
    """Receive offer, set it as remoted desc, create and send answer"""

    params = await req.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    # init connecion and add to set
    pc = RTCPeerConnection()
    pcs.add(pc)

    # outgoing audio (server -> client)
    audio_out_track = AgentAudioTrack()
    pc.addTrack(audio_out_track)

    # init the pipeline
    pipe = AgentPipeline(audio_out_track)
    await pipe.start()

    # process incoming audio track from client
    @pc.on("track")
    async def on_track(track):
        while True:
            frame = await track.recv()  # av audio frame
            pcm_chunk = frame.to_ndarray().tobytes()
            base64_audio = base64.b64encode(pcm_chunk).decode("utf-8")
            await pipe.audio_in_q.put(base64_audio)

        # shutdown pipeline
        @track.on("ended")
        async def track_end():
            await pipe.audio_in_q.put(None) # triggers flush
            await pipe.stop()

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"Connection state is {pc.connectionState}")
        if pc.connectionState in ("failed", "closed"):
            await pc.close()
            pcs.discard(pc)

    # handle offer (set incoming offer as remote desc)
    await pc.setRemoteDescription(offer)

    # send answer (create answer for the requested offer and send it back)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return JSONResponse(
        {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
    )
