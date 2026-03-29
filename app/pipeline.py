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

        # queues
        self.audio_in_q = in_q
        self.audio_out_q = out_q

        self.text_queue: asyncio.Queue[str] = asyncio.Queue(maxsize=50)
        self.response_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=100)

        # barge-in
        self.user_speaking = asyncio.Event()

        # services
        self.stt = STT(self.audio_in_q)
        self.llm = LLM(self.text_queue)
        self.tts = TTS(self.response_queue)

        self.tasks = []

    async def start(self):
        logger.info("[Pipeline]: Starting")

        specs = [
            ("stt_loop", self.stt_loop()),
            ("llm_loop", self.llm_loop()),
            ("tts_loop", self.tts_loop()),
        ]

        for name, coro in specs:
            t = asyncio.create_task(coro, name=name)
            t.add_done_callback(_make_task_guard(name))
            self.tasks.append(t)

        # keep running until all tasks finish (or are cancelled on stop())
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

        # await cancelled task to avoid warnings
        await asyncio.gather(*self.tasks)
        self.tasks = []

    async def stt_loop(self):
        try:
            user_query = ""
            async for msg in self.stt.stream():
                if not msg.is_final:
                    self.user_speaking.set()  # any activity → speaking
                    continue

                transcript = msg.transcript
                if not transcript:
                    continue

                logger.info(f"[STT]: {transcript}")
                self.user_speaking.set()

                commit_trigger = _find_commit_trigger(transcript, settings.COMMIT_WORDS)
                if commit_trigger:
                    clean = transcript[: len(transcript) - len(commit_trigger)].strip()
                    if clean:
                        user_query += " " + clean
                    final_query = user_query.strip()
                    if final_query:
                        await self.text_queue.put(final_query)
                        logger.info(f"[STT]: Committed: {final_query!r}")
                    user_query = ""
                    self.user_speaking.clear()
                else:
                    user_query += " " + transcript

        except Exception as e:
            logger.exception(f"[STT Loop]: Unexpected Error. {e}")
            raise

    async def llm_loop(self):

        try:
            async for text_chunk in self.llm.stream():
                await self.response_queue.put(text_chunk)
                logger.info(f"[LLM]: {text_chunk}")

        except Exception as e:
            logger.exception(f"[LLM Loop]: Unexpected Error. {e}")
            raise

    async def tts_loop(self):

        try:
            async for pcm_bytes in self.tts.stream():
                self.audio_out_q.put_nowait(pcm_bytes)

        except Exception as e:
            logger.exception(f"[TTS Loop]: Unexpected Error. {e}")
            raise
