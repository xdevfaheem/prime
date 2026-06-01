import asyncio
import enum
import sys

import numpy as np
from loguru import logger

from app.agent.cron import CronService
from app.agent.heartbeat import Heartbeat
from app.agent.orchestrator import Agent
from app.agent.tools.composio import ComposioBridge
from app.agent.tools.mcp import MCPBridge
from app.core.config import settings
from app.core.utils import (
    _make_task_guard,
)
from app.services.enhancer import SpeechEnhancer
from app.services.smart_turn import SmartTurnAnalyzer
from app.services.stt import STT
from app.services.tts import TTS
from app.transport import AgentAudioTrack


class AgentState(enum.Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    RESPONDING = "RESPONDING"


class AgentPipeline:
    def __init__(
        self,
        in_q: asyncio.Queue[np.ndarray],
        out_q: asyncio.Queue[bytes],
        agent_track: AgentAudioTrack,
    ):

        self.raw_audio_in_q = in_q
        self.raw_audio_out_q = out_q

        self.enhanced_audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
        self.transcript_q: asyncio.Queue[str] = asyncio.Queue(maxsize=50)
        self.response_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=100)

        # interruption state
        self.barge_in = asyncio.Event()
        self.state = AgentState.IDLE

        # audio buffer inbetween each turn
        self.audio_buf: list[np.ndarray] = []

        self.full_user_query = ""

        self.enhancer = SpeechEnhancer(self.raw_audio_in_q)
        self.turn_analyzer = SmartTurnAnalyzer()
        self.stt = STT(self.enhanced_audio_q)
        self.agent = Agent(self.transcript_q, self.barge_in)
        self.tts = TTS(self.response_q)
        self.heartbeat = Heartbeat(self.transcript_q)
        self.cron = CronService(self.response_q, self.transcript_q)

        # MCP bridge — connects at start(), injects tools into agent.tools registry
        self.mcp = MCPBridge(settings.WORKSPACE_DIR_PATH / "mcp_servers.json")
        self.composio = ComposioBridge()

        self.agent_track = agent_track
        self.tasks: list[asyncio.Task] = []
        self.running = False
        self.last_vad_signal = False
        self.turn_complete: bool = False

    async def start(self):

        if self.running:
            return
        self.running = True

        logger.info("[Pipeline]: Starting")

        await self.turn_analyzer.load() # load turn detection model
        await self.enhancer.load() # load audio enhancer model

        # load external tools as native ones
        await self.mcp.connect()
        if mcp_tools := self.mcp.get_tools():
            self.agent.tools.load_external_tools(mcp_tools)
            logger.info(f"[Pipeline]: {len(mcp_tools)} MCP tool(s) registered.")

        if composio_tools := await self.composio.get_tools():
            self.agent.tools.load_external_tools(composio_tools)
            logger.info(
                f"[Pipeline]: {len(composio_tools)} Composio tool(s) registered."
            )

        for name, coro in [
            ("enhancer_loop", self.enhancer_loop()),
            ("stt_loop", self.stt_loop()),
            ("agent_loop", self.agent_loop()),
            ("tts_loop", self.tts_loop()),
            ("heartbeat", self.heartbeat.run()),
            ("cron", self.cron.run()),
        ]:
            t = asyncio.create_task(coro, name=name)
            t.add_done_callback(_make_task_guard(name))
            self.tasks.append(t)

        # indicate startup
        self.response_q.put_nowait("System Initiated. Call me if needed.")

    async def stop(self):
        if not self.running:
            return
        self.running = False

        logger.info("[Pipeline]: Stopping")

        await asyncio.sleep(3)  # wait for tts synthesis and playback

        self.enhancer.running = False
        self.stt.running = False
        self.agent.running = False
        self.tts.running = False
        self.heartbeat.running = False
        self.cron.running = False

        for t in self.tasks:
            t.cancel()

        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.mcp.close()
        self.tasks = []

    def _transition_state(self, new_state: AgentState):
        caller_name = sys._getframe(1).f_code.co_name
        logger.info(
            f"[Pipeline]: {self.state.value} → {new_state.value} | called by {caller_name}"
        )

        self.state = new_state

    def _flush_output(self):
        self.agent_track.flush()
        for q in (
            self.raw_audio_out_q,
            self.response_q,
        ):
            while not q.empty():
                q.get_nowait()

    def _reset_turn(self):
        self.audio_buf.clear()
        self.full_user_query = ""
        self.turn_complete = False

    async def on_vad_start(self):
        if self.state == AgentState.IDLE:
            self._transition_state(AgentState.LISTENING)

        elif self.state == AgentState.RESPONDING:
            logger.info("[STT]: Barge-in detected")
            self.barge_in.set()  # signal interruption, stop tts, agent to abort
            self._flush_output()
            self._reset_turn()
            self._transition_state(AgentState.LISTENING)

    async def on_vad_stop(self):
        if self.state != AgentState.LISTENING or not self.audio_buf:
            return

        # run end-of-turn detection
        turn_audio_buffer = np.concatenate(self.audio_buf).flatten()
        complete, prob = await self.turn_analyzer.analyze(turn_audio_buffer)

        if not complete:
            logger.debug(f"[SmartTurn]: Incomplete (p={prob:.3f})")
            self.turn_complete = False
            return
        logger.debug(f"[SmartTurn]: Complete (p={prob:.3f})")
        self.turn_complete = True

    async def stt_loop(self):
        async for response in self.stt.stream():
            transcript = response.data.transcript.strip()
            if transcript:
                logger.debug(f"[STT]: User said: '{transcript}'")
                self.full_user_query += " " + transcript
            else:
                logger.debug("[STT]: User said nothing!")
                continue

            if self.turn_complete:
                query = self.full_user_query.strip()
                self._reset_turn()
                logger.info(f"[Pipeline]: Committing: '{query}'")
                self.barge_in.clear()
                await self.transcript_q.put(query)
                self._transition_state(AgentState.RESPONDING)

    async def enhancer_loop(self):
        async for enhanced_chunk, vad_signal in self.enhancer.stream():

            # float32 -> int16/signed16 -> bytes, for stt, pushed first, transcription is gated with listening
            enhanced_int16 = (np.clip(enhanced_chunk, -1.0, 1.0) * 32767).astype(
                np.int16
            )
            await self.enhanced_audio_q.put(enhanced_int16.tobytes())

            # fire vad edge handlers, done first so state is upto date
            if vad_signal != self.last_vad_signal:
                self.last_vad_signal = vad_signal
                logger.info(
                    f"[VAD]: {'Speech started' if vad_signal else 'Speech ended'}"
                )
                if vad_signal:
                    await self.on_vad_start()
                else:
                    await self.on_vad_stop()

            # accumulate audio while user is speaking, includes intra-turn silence (informative for intonation).
            if self.state == AgentState.LISTENING:
                self.audio_buf.append(enhanced_chunk)


    async def agent_loop(self):
        async for text_chunk in self.agent.stream():
            await self.response_q.put(text_chunk)
            logger.info(f"[LLM]: {text_chunk}")

    async def tts_loop(self):
        async for pcm_bytes in self.tts.stream():
            if self.barge_in.is_set():
                continue

            if pcm_bytes is not None:
                await self.raw_audio_out_q.put(pcm_bytes)
            else:
                if self.state == AgentState.RESPONDING:
                    await self.agent_track.playback_done.wait()
                    if not self.barge_in.is_set():
                        self._transition_state(AgentState.IDLE)
