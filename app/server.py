import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import av
import numpy as np
from aiortc import (
    MediaStreamError,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.mediastreams import AudioStreamTrack
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger

from app.core import logging
from app.core.config import settings
from app.pipeline import AgentPipeline
from app.transport import AgentAudioTrack

WEB_CLIENT_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "clients" / "web-client.html"
)
RTC_CONFIG = RTCConfiguration(
    iceServers=[
        RTCIceServer(urls="stun:stun.l.google.com:19302"),
        RTCIceServer(urls="stun:stun1.l.google.com:19302"),
    ]
)


@asynccontextmanager
async def lifespan_func(app: FastAPI):
    logging.setup()
    logger.info("[Server]: Starting up...")

    app.state.pcs: set[RTCPeerConnection] = set()
    app.state.pipeline = AgentPipeline()
    await app.state.pipeline.startup()

    yield

    logger.info("[Server]: Shutting down...")
    await asyncio.gather(
        *(pc.close() for pc in list(app.state.pcs)), return_exceptions=True
    )
    app.state.pcs.clear()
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
    return HTMLResponse(WEB_CLIENT_PATH.read_text(encoding="utf-8"))


@app.post("/offer", name="Signalling Endpoint")
async def signal(req: Request):
    """Handle incoming peer offer, create and respond with answer."""
    params = await req.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    pl: AgentPipeline = req.app.state.pipeline
    pcs: set[RTCPeerConnection] = req.app.state.pcs

    # Close any existing peer so the newest client cleanly takes over the session.
    if pcs:
        logger.info("[Server]: Replacing active peer connection")
        old_pcs = list(pcs)
        pcs.clear()
        await pl.stop_session()
        await asyncio.gather(*(old.close() for old in old_pcs), return_exceptions=True)

    # init connection and add to set
    pc = RTCPeerConnection(configuration=RTC_CONFIG)
    pcs.add(pc)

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
        if pc not in pcs:
            return

        if pc.connectionState == "connecting":
            await pl.start_session(agent_track)
        elif pc.connectionState in ("failed", "closed"):
            pcs.discard(pc)
            await pl.stop_session()
            await pc.close()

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
        block_size = settings.PIPELINE_INPUT_NUM_FRAMES
        buf = np.empty(0, dtype=np.float32)

        try:
            while track.readyState == "live":
                frame = await track.recv()
                if pc not in pcs:
                    break
                for f in resampler.resample(frame):
                    samples = f.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
                    buf = np.concatenate((buf, samples))
                    while len(buf) >= block_size:
                        await pl.raw_audio_in_q.put(buf[:block_size].copy())
                        buf = buf[block_size:]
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
