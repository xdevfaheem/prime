import asyncio
import enum
import queue
import traceback

from loguru import logger

from app.agent.cron import CronService
from app.agent.heartbeat import Heartbeat
from app.agent.orchestrator import Agent
from app.agent.tools.composio import ComposioBridge
from app.agent.tools.mcp import MCPBridge
from app.core.config import settings
from app.core.utils import (
    _contains_stop_words,
    _contains_wake_word,
    _make_task_guard,
)
from app.services.stt import STT
from app.services.tts import TTS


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
        self.agent = Agent(self.text_queue, self.user_speaking)
        self.tts = TTS(self.response_queue)
        self.heartbeat = Heartbeat(self.response_queue)
        self.cron = CronService(self.response_queue, self.text_queue)

        # MCP bridge — connects at start(), injects tools into agent.tools registry
        self.mcp = MCPBridge(settings.WORKSPACE_DIR_PATH / "mcp_servers.json")
        self.composio = ComposioBridge()

        self.tasks: list[asyncio.Task] = []
        self._silence_timer: asyncio.TimerHandle | None = None

        # curent accumulated user's query
        self.full_user_query = ""

    async def start(self):
        logger.info("[Pipeline]: Starting")

        # Connect MCP servers and inject their tools before the agent loop starts
        await self.mcp.connect()
        mcp_tools = self.mcp.get_tools()
        if mcp_tools:
            self.agent.tools.load_external_tools(mcp_tools)
            logger.info(f"[Pipeline]: {len(mcp_tools)} MCP tool(s) registered.")

        # Composio tools  ← new block, same pattern as MCP
        composio_tools = await self.composio.get_tools()
        if composio_tools:
            self.agent.tools.load_external_tools(composio_tools)
            logger.info(
                f"[Pipeline]: {len(composio_tools)} Composio tool(s) registered."
            )

        for name, coro in [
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
        self.response_queue.put_nowait("System Initiated. Call me if needed.")

        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def stop(self):
        if not self.tasks:
            return

        logger.info("[Pipeline]: Stopping")

        # indicate startup
        await asyncio.sleep(3)  # wait for tts synthesis and playback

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

    def _handle_barge_in(self):
        logger.info("[STT]: Barge-in detected")
        self.tts.interrupt = True
        self.user_speaking.set()
        self._flush_queues()
        self._transition_state(AgentState.LISTENING)

    async def stt_loop(self):
        _speech_start: float | None = None
        _barge_in_task: asyncio.Task | None = None
        _commit_task: asyncio.Task | None = None

        _MIN_BARGE_IN_MS = settings.INTERRUPTION_TIMEOUT
        _COMMIT_PAUSE_MS = settings.COMMIT_TIMEOUT
        _MIN_COMMIT_WORDS = 2

        def cancel(task):
            if task:
                task.cancel()
            return None

        async def _barge_in_after_delay():
            await asyncio.sleep(_MIN_BARGE_IN_MS / 1000 + 0.1)
            if self.state == AgentState.RESPONDING:
                logger.debug(
                    f"[STT]: Barge-in triggered (still speaking after {_MIN_BARGE_IN_MS}ms)"
                )
                self._handle_barge_in()

        async def _commit_after_pause():
            await asyncio.sleep(_COMMIT_PAUSE_MS / 1000)
            query = self.full_user_query.strip()
            self.full_user_query = ""
            if not query or len(query.split()) < _MIN_COMMIT_WORDS:
                logger.debug(f"[STT]: Dropped short utterance: {query!r}")
                return
            logger.info(f"[STT]: Committing: {query!r}")
            self.tts.interrupt = False
            self.user_speaking.clear()
            await self.text_queue.put(query)
            self._transition_state(AgentState.RESPONDING)

        async for message in self.stt.stream():
            if message.type == "events":
                signal = message.data.signal_type

                if signal == "START_SPEECH":
                    logger.info("[STT]: User started speaking")
                    _speech_start = message.data.occured_at
                    if self.state == AgentState.RESPONDING:
                        _barge_in_task = cancel(_barge_in_task)
                        _barge_in_task = asyncio.create_task(_barge_in_after_delay())
                    elif self.state == AgentState.LISTENING:
                        _commit_task = cancel(_commit_task)

                elif signal == "END_SPEECH":
                    logger.info("[STT]: User stopped speaking")
                    if self.state == AgentState.RESPONDING and _speech_start:
                        _barge_in_task = cancel(_barge_in_task)
                        duration_ms = (message.data.occured_at - _speech_start) * 1000
                        if duration_ms >= _MIN_BARGE_IN_MS:
                            self._handle_barge_in()
                        else:
                            logger.debug(
                                f"[STT]: Ignored short speech ({duration_ms:.0f}ms)"
                            )
                    elif self.state == AgentState.LISTENING:
                        _commit_task = cancel(_commit_task)
                        _commit_task = asyncio.create_task(_commit_after_pause())
                    _speech_start = None

            elif message.type == "data":
                transcript = message.data.transcript.strip()
                if not transcript:
                    continue
                logger.info(f"[STT]: User Said: {transcript}")

                if self.state == AgentState.IDLE:
                    if _contains_wake_word(transcript):
                        self.full_user_query = ""
                        await self.response_queue.put("Waking up, listening.")
                        self._transition_state(AgentState.LISTENING)
                    continue

                if self.state == AgentState.RESPONDING:
                    continue

                # LISTENING
                if _contains_stop_words(transcript):
                    _commit_task = cancel(_commit_task)
                    self.full_user_query = ""
                    self.user_speaking.clear()
                    await self.response_queue.put("Going to sleep.")
                    self._transition_state(AgentState.IDLE)
                    continue

                self.full_user_query += " " + transcript
                logger.debug(f"[STT]: Accumulated: {self.full_user_query.strip()!r}")

    async def agent_loop(self):
        async for text_chunk in self.agent.stream():
            # llm inside _handle_barge_in and yield None sentinel to flush tts
            await self.response_queue.put(text_chunk)
            logger.info(f"[LLM]: {text_chunk}")

    async def tts_loop(self):

        async for pcm_bytes in self.tts.stream():
            if self.user_speaking.is_set() or self.tts.interrupt:
                continue
            self.audio_out_q.put_nowait(pcm_bytes)

            if pcm_bytes is None and self.state == AgentState.RESPONDING:
                # Wait until player has consumed all buffered audio before
                while self.audio_out_q.qsize() > 0:
                    await asyncio.sleep(0.5)
                self._transition_state(AgentState.LISTENING)
