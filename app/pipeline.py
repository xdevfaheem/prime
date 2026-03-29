import asyncio
import queue

from loguru import logger

from app.core.config import settings
from app.services.llm import LLM
from app.services.stt import STT
from app.services.tts import TTS
from app.utils import _find_commit_trigger, _make_task_guard


class AgentPipeline:
    def __init__(self, in_q: asyncio.Queue, out_q: queue.Queue):
        self.audio_in_q = in_q
        self.audio_out_q = out_q

        self.text_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=50)
        self.response_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=100)

        self.user_speaking = asyncio.Event()

        self.stt = STT(self.audio_in_q)
        self.llm = LLM(self.text_queue)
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

        # keep running until all tasks finish (or are cancelled on stop())
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []

    async def stt_loop(self):
        user_query = ""
        async for msg in self.stt.stream():
            if not msg.is_final:
                self.user_speaking.set()
                continue

            logger.info(f"[STT]: {msg.transcript}")
            self.user_speaking.set()

            commit_trigger = _find_commit_trigger(msg.transcript, settings.COMMIT_WORDS)
            if commit_trigger:
                clean = msg.transcript[: len(msg.transcript) - len(commit_trigger)].strip()
                if clean:
                    user_query += " " + clean
                if final_query := user_query.strip():
                    await self.text_queue.put(final_query)
                    logger.info(f"[STT]: Committed: {final_query!r}")
                user_query = ""
                self.user_speaking.clear()
            else:
                user_query += " " + msg.transcript

    async def llm_loop(self):
        async for text_chunk in self.llm.stream():
            await self.response_queue.put(text_chunk)
            logger.info(f"[LLM]: {text_chunk}")

    async def tts_loop(self):
        async for pcm_bytes in self.tts.stream():
            self.audio_out_q.put_nowait(pcm_bytes)
