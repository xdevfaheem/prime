import asyncio
from contextlib import asynccontextmanager

import av
import numpy as np
from aiortc import MediaStreamError, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import AudioStreamTrack
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger

from app.core import logging
from app.core.config import settings
from app.pipeline import AgentPipeline
from app.transport import AgentAudioTrack

@asynccontextmanager
async def lifespan_func(app: FastAPI):

    logging.setup()
    logger.info("[Server]: Starting up...")

    app.state.pipeline = AgentPipeline()
    await app.state.pipeline.startup()

    yield

    logger.info("[Server]: Shutting down...")
    await app.state.pipeline.shutdown()
    logger.remove()


app = FastAPI(
    title="Prime",
    description="Prime's WebRTC signalling server",
    lifespan=lifespan_func,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in prod
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)


@app.get("/", response_class=HTMLResponse)
async def home():
    with open("assets/clients/web-client.html", "r") as f:
        return HTMLResponse(f.read())


@app.post("/offer", name="Signalling Endpoint")
async def signal(req: Request):
    """Handle incoming peer offer, create and respond with answer"""

    params = await req.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    # init connecion and add to set
    pc = RTCPeerConnection(
        # RTCConfiguration(iceServers=[RTCIceServer(urls="stun:stun.l.google.com:19302")])
    )

    pl: AgentPipeline = req.app.state.pipeline

    # outgoing audio (server -> client)
    agent_track = AgentAudioTrack(pl.raw_audio_out_q)
    pc.addTrack(agent_track)

    ice_complete = asyncio.Event()

    @pc.on("icegatheringstatechange")
    def on_ice_gathering_state():
        logger.info(f"ICE State: {pc.iceGatheringState}")
        if pc.iceGatheringState == "complete":
            ice_complete.set()

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"Connection State: {pc.connectionState}")

        if pc.connectionState == "connecting":
            await pl.start_session(agent_track)

        if pc.connectionState in ("failed", "closed"):
            await pl.stop_session()

    # process incoming audio track from client
    @pc.on("track")
    async def on_track(track: AudioStreamTrack):

        @track.on("ended")
        async def on_track_end():
            logger.info("Track ended.")

        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=settings.PIPELINE_INPUT_SAMPLE_RATE,
        )

        try:
            while track.readyState == "live":
                frame = await track.recv()
                for f in resampler.resample(frame):
                    pcm_array = f.to_ndarray()  # (1, 320)
                    samples = pcm_array.astype(np.float32) / 32768.0
                    await pl.raw_audio_in_q.put(samples)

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

    if pc.iceGatheringState == "complete":
        ice_complete.set()

    await asyncio.wait_for(ice_complete.wait(), timeout=10)

    return JSONResponse(
        {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
    )
