import asyncio
import enum
import queue
import traceback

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
    def __init__(self, in_q: asyncio.Queue, out_q: queue.Queue):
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

    def _transition_state(self, new_state: AgentState):
        stack = traceback.extract_stack()
        caller = stack[-2]  # last is current function, so -2 is caller
        logger.info(
            f"[Pipeline]: {self.state.value} → {new_state.value} | called by {caller.name}"
        )
        self.state = new_state

    def _flush_queues(self):
        while True:
            try:
                self.audio_out_q.get_nowait()
            except queue.Empty:
                break

        for q in (self.response_queue, self.text_queue):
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
        self._transition_state(AgentState.IDLE)

    def _handle_barge_in(self):
        logger.info("[STT]: Barge-in detected")
        self.user_speaking.set()
        self._flush_queues()
        self._cancel_silence_timer()
        self._transition_state(AgentState.LISTENING)

    async def stt_loop(self):
        full_user_query = ""

        async for message in self.stt.stream():
            if message.type == "events":
                signal = message.data.signal_type

                if signal == "START_SPEECH":
                    logger.info("[STT]: User started speaking")
                    if self.state == AgentState.RESPONDING:
                        self._handle_barge_in()
                        continue

                elif signal == "END_SPEECH":
                    logger.info("[STT]: User stopped speaking")
                    # clear user_speaking once commit triggered

            elif message.type == "data":
                transcript = message.data.transcript.strip()
                if not transcript.strip():
                    continue

                logger.info(f"[STT]: User Said: {transcript}")

                if self.state == AgentState.IDLE:
                    if _contains_wake_word(transcript):
                        await self.response_queue.put("Waking up, listening.")
                        self._transition_state(AgentState.LISTENING)
                        self._reset_silence_timer()
                        full_user_query = ""
                    continue

                # listening
                if _contains_stop_words(transcript):
                    self.user_speaking.clear()
                    await self.response_queue.put("Going to sleep.")
                    self._cancel_silence_timer()
                    self._transition_state(AgentState.IDLE)
                    continue

                commit_trigger = _find_commit_trigger(transcript, settings.COMMIT_WORDS)
                if commit_trigger:
                    logger.debug(f"[STT]: Commit word detected - {commit_trigger}")
                    clean = transcript.rsplit(commit_trigger, 1)[0].strip()
                    if clean:
                        full_user_query += " " + clean
                    logger.info(f"[STT]: {full_user_query!r}")
                    self.user_speaking.clear()
                    self._cancel_silence_timer()
                    await self.text_queue.put(full_user_query)
                    self._transition_state(AgentState.RESPONDING)
                    full_user_query = ""
                else:
                    full_user_query += transcript + " "

    async def llm_loop(self):
        async for text_chunk in self.llm.stream():
            # llm inside _handle_barge_in and yield None sentinel to flush tts
            await self.response_queue.put(text_chunk)
            logger.info(f"[LLM]: {text_chunk}")

    async def tts_loop(self):
        async for pcm_bytes in self.tts.stream():
            if self.user_speaking.is_set():
                continue
            self.audio_out_q.put_nowait(pcm_bytes)

            if pcm_bytes is None and self.state == AgentState.RESPONDING:
                # Wait until player has consumed all buffered audio before
                while self.audio_out_q.qsize() > 0:
                    await asyncio.sleep(0.05)
                self._transition_state(AgentState.LISTENING)
                self._reset_silence_timer()
