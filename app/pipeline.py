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
        """Drain stale LLM chunks and buffered audio so interruption is immediate."""

        # llm q
        while not self.text_queue.empty():
            self.text_queue.get_nowait()

        # tts q
        while not self.response_queue.empty():
            self.response_queue.get_nowait()

        # speaker q
        while not self.audio_out_q.empty():
            self.audio_out_q.get_nowait()

    async def stt_loop(self):
        full_user_query = ""

        async for msg in self.stt.stream():
            transcript = msg.get("transcript", "").strip()
            is_final = msg.get("is_final", False)

            logger.debug(
                f"[STT]: {'[FINAL]' if is_final else '[PARTIAL]'} {transcript!r}"
            )

            # watch for interruption when responding (speaking)
            if self.state == AgentState.RESPONDING:
                if not is_final:
                    logger.info("[STT]: Barge-in detected")
                    self.user_speaking.set()
                    self._flush_queues()
                    self._transition(AgentState.LISTENING)
                continue

            if not is_final or not transcript:
                continue

            # watch for wake word when on idle
            if self.state == AgentState.IDLE:
                if _contains_wake_word(transcript):
                    await self.response_queue.put(
                        "Waking up... Listening for query"
                    )  # change later
                    full_user_query = ""
                    self._transition(AgentState.LISTENING)
                continue

            # watch for stop words for exit
            if _contains_stop_words(transcript):
                await self.response_queue.put(
                    "Entering Sleep. Wake me up if needed."
                )  # change later
                full_user_query = ""
                self._transition(AgentState.IDLE)
                continue

            # check for commit words
            commit_trigger = _find_commit_trigger(transcript, settings.COMMIT_WORDS)

            if commit_trigger:
                clean = transcript.rsplit(commit_trigger, 1)[0].strip()
                if clean:
                    full_user_query += " " + clean
                logger.info(f"[STT]: Committed: {full_user_query!r}")
                self.user_speaking.clear()
                await self.text_queue.put(full_user_query.rstrip())
                self._transition(AgentState.RESPONDING)
                full_user_query = ""
            else:
                full_user_query += transcript + " "

            if msg.get("is_last"):
                logger.info("[STT]: Session complete")
                break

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
