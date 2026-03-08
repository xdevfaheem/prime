import asyncio
import base64

import av
import numpy as np
from aiortc.mediastreams import MediaStreamTrack

from app.core.config import settings
from app.services.llm import LLM
from app.services.stt import STT
from app.services.tts import TTS


class AgentAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self.track_q = asyncio.Queue()

    async def recv(self):
        return await self.track_q.get()

    async def push(self, b64_audio: str):

        pcm_bytes = base64.b64decode(b64_audio)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = settings.OUTPUT_SAMPLE_RATE
        await self.track_q.put(frame)


class AgentPipeline:
    def __init__(self, out_track: AgentAudioTrack):
        self.audio_out_track = out_track

        # queues
        self.audio_in_q = asyncio.Queue()
        self.text_queue = asyncio.Queue()
        self.response_queue = asyncio.Queue()

        # barge-in (interruption)
        self.user_speaking = asyncio.Event()

        self.tasks = []

    async def start(self):

        self.tasks = [
            asyncio.create_task(self.stt_loop()),
            asyncio.create_task(self.llm_loop()),
            asyncio.create_task(self.tts_loop()),
        ]

    async def stop(self):
        for t in self.tasks:
            t.cancel()

    async def stt_loop(self):
        stt_cls = STT(self.audio_in_q)
        user_query = ""

        async for message in stt_cls.stream():
            if message.get("type") == "speech_start":
                self.user_speaking.set()

            elif message.get("type") == "speech_end":
                self.user_speaking.clear()

            elif message.get("type") == "transcript":
                transcript = message.get("text")

                commit_trigger = next(
                    (s for s in settings.COMMIT_WORDS if transcript.endswith(s)), None
                )
                if commit_trigger:
                    self.text_queue.put(user_query.removesuffix(commit_trigger))
                    user_query = ""
                else:
                    user_query += transcript

    async def llm_loop(self):
        llm_cls = LLM(self.text_queue)

        async for text_chunk in llm_cls.stream():
            await self.response_queue.put(text_chunk)

    async def tts_loop(self):
        tts_cls = TTS(self.response_queue)

        async for audio_chunk in tts_cls.stream():

            if self.user_speaking.is_set():
                # TODO: barge in should append somethign like (... interuptted bey user)
                break

            await self.audio_out_track.push(audio_chunk)
