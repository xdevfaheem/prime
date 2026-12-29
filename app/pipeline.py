import asyncio
import enum
import sys
import time

import numpy as np
from loguru import logger

from app.agent.orchestrator import Agent
from app.core.utils import _make_task_guard, cancel_task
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
    def __init__(self):
        self.raw_audio_in_q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=100)
        self.raw_audio_out_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)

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
        self.tts = TTS(self.response_q, self.barge_in)

        self.agent_track: AgentAudioTrack | None = None
        self.tasks: list[asyncio.Task] = []
        self._turn_task: asyncio.Task | None = None
        self._lifecycle_lock = asyncio.Lock()
        self.running = False
        self.last_vad_signal = False
        self.turn_complete = False

        # per-turn latency metrics (monotonic seconds)
        self._vad_stop_t: float | None = None
        self._commit_t: float | None = None
        self._first_text_t: float | None = None
        self._smart_turn_ms: float = 0.0
        self._eou_history_ms: list[float] = []

    async def startup(self):
        await asyncio.gather(
            self.enhancer.load(),
            self.turn_analyzer.load(),
            self.agent.tools.load(),
        )

    async def shutdown(self):
        await self.stop_session()
        await self.agent.close()
        await self.agent.tools.close()

    async def start_session(self, agent_track: AgentAudioTrack):
        async with self._lifecycle_lock:
            if self.running:
                return
            self.running = True
            self.agent_track = agent_track
            self.barge_in.clear()
            self.last_vad_signal = False
            self._reset_turn()

            # build system prompt per-session
            await self.agent.context.load()

            logger.info("[Pipeline]: Starting...")
            for name, coro in [
                ("enhancer_loop", self.enhancer_loop()),
                ("stt_loop", self.stt_loop()),
                ("agent_loop", self.agent_loop()),
                ("tts_loop", self.tts_loop()),
            ]:
                t = asyncio.create_task(coro, name=name)
                t.add_done_callback(_make_task_guard(name))
                self.tasks.append(t)

            # indicate startup (transition to RESPONDING so barge-in works on greeting)
            self._transition_state(AgentState.RESPONDING)
            self.response_q.put_nowait("System Initiated. Call me if needed.")
            self.response_q.put_nowait(None)
            logger.info("[Pipeline]: Started")

    async def stop_session(self):
        async with self._lifecycle_lock:
            if not self.running:
                return
            self.running = False

            logger.info("[Pipeline]: Stopping...")
            await cancel_task(self._turn_task)
            self._turn_task = None
            for t in self.tasks:
                t.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
            self.tasks.clear()

            self._drain_queues()
            self._reset_turn()
            self.barge_in.clear()
            self.last_vad_signal = False
            self.state = AgentState.IDLE
            self.agent_track = None
            logger.info("[Pipeline]: Stopped")

    def _drain_queues(self):
        for q in (
            self.raw_audio_in_q,
            self.raw_audio_out_q,
            self.enhanced_audio_q,
            self.transcript_q,
            self.response_q,
        ):
            while not q.empty():
                q.get_nowait()

    def _transition_state(self, new_state: AgentState):
        caller_name = sys._getframe(1).f_code.co_name
        logger.info(
            f"[Pipeline]: {self.state.value} → {new_state.value} | called by {caller_name}"
        )
        self.state = new_state

    def _flush_output(self):
        if self.agent_track is not None:
            self.agent_track.flush()
        for q in (self.raw_audio_out_q, self.response_q):
            while not q.empty():
                q.get_nowait()

    def _reset_turn(self):
        self.audio_buf.clear()
        self.full_user_query = ""
        self.turn_complete = False

    async def _commit_turn(self):
        query = self.full_user_query.strip()
        if not query:
            return
        self._commit_t = time.monotonic()
        self._first_text_t = None
        self._reset_turn()
        logger.info(f"[Turn]: '{query}'")
        self.barge_in.clear()
        await self.transcript_q.put(query)
        self._transition_state(AgentState.RESPONDING)

    async def _on_vad_start(self):
        await cancel_task(self._turn_task)
        self._turn_task = None
        self.turn_complete = False

        if self.state == AgentState.IDLE:
            self._transition_state(AgentState.LISTENING)
        elif self.state == AgentState.RESPONDING:
            logger.info("[VAD]: Barge-in detected")
            self.barge_in.set()
            self._flush_output()
            self._reset_turn()
            self._transition_state(AgentState.LISTENING)

    async def _check_turn_end(self, turn_audio_buffer: np.ndarray):
        t0 = time.monotonic()
        complete, prob = await self.turn_analyzer.analyze(turn_audio_buffer)
        self._smart_turn_ms = (time.monotonic() - t0) * 1000
        logger.debug(
            f"[SmartTurn]: {'Complete' if complete else 'Incomplete'} "
            f"(p={prob:.3f}, {self._smart_turn_ms:.0f}ms)"
        )
        if not complete or self.state != AgentState.LISTENING:
            self.turn_complete = False
            return

        self.turn_complete = True
        if self.full_user_query.strip():
            await self._commit_turn()

    async def _on_vad_stop(self):
        if self.state != AgentState.LISTENING or not self.audio_buf:
            return
        self._vad_stop_t = time.monotonic()
        await cancel_task(self._turn_task)
        buf = np.concatenate(self.audio_buf).flatten()
        # run end-of-turn detection off the enhancer loop so audio keeps flowing to STT uninterrupted.
        self._turn_task = asyncio.create_task(self._check_turn_end(buf))
        self._turn_task.add_done_callback(_make_task_guard("smart_turn"))

    async def stt_loop(self):
        async for response in self.stt.stream():
            if self.state == AgentState.RESPONDING:
                continue

            transcript = response.strip()
            if transcript:
                logger.debug(f"[STT]: User said: '{transcript}'")
                self.full_user_query += " " + transcript
            else:
                logger.debug("[STT]: User said nothing!")
                continue

            if self.turn_complete:
                await self._commit_turn()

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
                    await self._on_vad_start()
                else:
                    await self._on_vad_stop()

            # accumulate audio while user is speaking, includes intra-turn silence (informative for intonation).
            if self.state == AgentState.LISTENING:
                self.audio_buf.append(enhanced_chunk)

    async def agent_loop(self):
        async for text_chunk in self.agent.stream():
            if text_chunk is not None and self._first_text_t is None and self._commit_t:
                self._first_text_t = time.monotonic()
            await self.response_q.put(text_chunk)
            if text_chunk is not None:
                logger.debug(f"[LLM]: {text_chunk}")

    async def tts_loop(self):
        async for pcm_bytes in self.tts.stream():
            if self.barge_in.is_set():
                continue

            if pcm_bytes is not None:
                if self._vad_stop_t is not None:
                    now = time.monotonic()
                    eou_ms = (now - self._vad_stop_t) * 1000
                    commit_ms = (
                        (self._commit_t - self._vad_stop_t) * 1000
                        if self._commit_t
                        else 0.0
                    )
                    chunk_ms = (
                        (self._first_text_t - self._commit_t) * 1000
                        if self._first_text_t and self._commit_t
                        else 0.0
                    )
                    tts_ms = (
                        (now - self._first_text_t) * 1000 if self._first_text_t else 0.0
                    )
                    self._eou_history_ms.append(eou_ms)
                    p50, p95 = np.percentile(self._eou_history_ms, [50, 95])
                    logger.info(
                        f"[Metrics] turn={len(self._eou_history_ms)} | "
                        f"eou={eou_ms:.0f}ms | commit={commit_ms:.0f}ms "
                        f"smart_turn={self._smart_turn_ms:.0f}ms "
                        f"llm_ttft={(self.agent.last_ttft_ms or 0):.0f}ms "
                        f"llm_chunk={chunk_ms:.0f}ms tts_ttfb={tts_ms:.0f}ms | "
                        f"p50={p50:.0f}ms p95={p95:.0f}ms"
                    )
                    self._vad_stop_t = None
                await self.raw_audio_out_q.put(pcm_bytes)
            elif self.state == AgentState.RESPONDING and self.agent_track is not None:
                await self.agent_track.playback_done.wait()
                if not self.barge_in.is_set():
                    self._transition_state(AgentState.IDLE)
