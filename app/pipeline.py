import asyncio
import enum

from loguru import logger

from app.core.config import settings
from app.services.llm import LLM
from app.services.stt import STT
from app.services.tts import TTS
from app.utils import (
    _contains_stop_words,
    _contains_wake_word,
    _find_commit_trigger,
    _make_task_guard,
)


class AgentState(enum.Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    RESPONDING = "RESPONDING"


class AgentPipeline:
    def __init__(self, in_q: asyncio.Queue, out_q: asyncio.Queue):
        self.audio_in_q = in_q
        self.audio_out_q = out_q

        self.text_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=50)
        self.response_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=100)

        # Set by STT when user speaks mid-response; cleared when new query is committed.
        self.user_speaking = asyncio.Event()
        self.state = AgentState.IDLE

        self.stt = STT(self.audio_in_q)
        self.llm = LLM(self.text_queue, self.user_speaking)
        self.tts = TTS(self.response_queue)

        self.tasks: list[asyncio.Task] = []
        self._silence_timer: asyncio.TimerHandle | None = None

    async def start(self):
        logger.info("[Pipeline]: Starting")

        for name, coro in [
            ("stt_loop", self.stt_loop()),
            ("llm_loop", self.llm_loop()),
            ("tts_loop", self.tts_loop()),
        ]:

            t = asyncio.create_task(coro, name=name)
            t.add_done_callback(_make_task_guard(name))
            self.tasks.append(t)

        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def stop(self):
        if not self.tasks:
            return

        logger.info("[Pipeline]: Stopping")

        self.stt.running = False
        self.llm.running = False
        self.tts.running = False

        for t in self.tasks:
            t.cancel()

        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []

    def _transition(self, new_state: AgentState):
        logger.info(f"[Pipeline]: {self.state.value} → {new_state.value}")
        self.state = new_state

    def _flush_queues(self):
        for q in (self.text_queue, self.response_queue, self.audio_out_q):
            while not q.empty():
                q.get_nowait()

    def _reset_silence_timer(self):
        loop = asyncio.get_running_loop()
        if self._silence_timer:
            self._silence_timer.cancel()
        self._silence_timer = loop.call_later(
            settings.SILENCE_TIMEOUT, self._on_silence_timeout
        )

    def _cancel_silence_timer(self):
        if self._silence_timer:
            self._silence_timer.cancel()
            self._silence_timer = None

    def _on_silence_timeout(self):
        logger.info("[Pipeline]: Silence timeout")
        self.response_queue.put_nowait("Going to sleep.")
        self._cancel_silence_timer()
        self._transition(AgentState.IDLE)


    async def _on_idle(self, transcript: str):
        if _contains_wake_word(transcript):
            await self.response_queue.put("Waking up, listening.")
            self._transition(AgentState.LISTENING)
            self._reset_silence_timer()

    def _on_responding(self, is_final: bool):
        if not is_final:
            logger.info("[STT]: Barge-in detected")
            self.user_speaking.set()
            self._flush_queues()
            self._cancel_silence_timer()
            self._transition(AgentState.LISTENING)

    async def _on_listening(self, transcript: str):
        self._reset_silence_timer()

        if _contains_stop_words(transcript):
            await self.response_queue.put("Going to sleep.")
            self._cancel_silence_timer()
            self._transition(AgentState.IDLE)
            return

        commit_trigger = _find_commit_trigger(transcript, settings.COMMIT_WORDS)
        if commit_trigger:
            query = transcript.rsplit(commit_trigger, 1)[0].strip()
            if query:
                logger.info(f"[STT]: Committed: {query!r}")
                self.user_speaking.clear()
                self._cancel_silence_timer()
                await self.text_queue.put(query)
                self._transition(AgentState.RESPONDING)

    # ── Loops ─────────────────────────────────────────────────────────────────

    async def stt_loop(self):
        async for msg in self.stt.stream():

            transcript = msg.get("transcript", "").strip()
            is_final = msg.get("is_final", False)

            if self.state == AgentState.RESPONDING:
                self._on_responding(is_final)
                continue

            if not is_final or not transcript:
                continue

            transcript = transcript.strip()
            logger.debug(f"[STT]: [FINAL] {transcript!r}")

            if self.state == AgentState.IDLE:
                await self._on_idle(transcript)
            elif self.state == AgentState.LISTENING:
                await self._on_listening(transcript)

    async def llm_loop(self):
        async for text_chunk in self.llm.stream():
            if self.user_speaking.is_set():
                continue
            await self.response_queue.put(text_chunk)
            logger.info(f"[LLM]: {text_chunk}")

    async def tts_loop(self):
        async for pcm_bytes in self.tts.stream():
            if self.user_speaking.is_set():
                continue
            await self.audio_out_q.put(pcm_bytes)

            # get back to listening right after tts completes speaking
            if pcm_bytes is None and self.state == AgentState.RESPONDING:
                self._transition(AgentState.LISTENING)
                self._reset_silence_timer()
