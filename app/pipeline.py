import asyncio
import base64
import fractions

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
        self.track_q = asyncio.Queue(maxsize=50)

    async def recv(self):
        return await self.track_q.get()

    async def push(self, b64_audio: str):

        pcm_bytes = base64.b64decode(b64_audio)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        samples = samples.reshape(1, -1)  # (channel, samples)

        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = settings.OUTPUT_SAMPLE_RATE
        frame.pts = None  # let aiortc compute timestamp
        frame.time_base = fractions.Fraction(1, settings.OUTPUT_SAMPLE_RATE)

        # drop frames, if incase out q might be full coz of webrtc lag, rather than stalling the pipeline
        try:
            self.track_q.put_nowait(frame)
        except asyncio.QueueFull:
            pass


class AgentPipeline:
    def __init__(self, out_track: AgentAudioTrack):
        self.audio_out_track = out_track

        # queues
        self.audio_in_q = asyncio.Queue(maxsize=50)
        self.text_queue = asyncio.Queue(maxsize=35)
        self.response_queue = asyncio.Queue(maxsize=50)

        # barge-in (interruption)
        self.user_speaking = asyncio.Event()

        # services
        self.stt = STT(self.audio_in_q)
        self.llm = LLM(self.text_queue)
        self.tts = TTS(self.response_queue)

        self.tasks = []

    async def start(self):

        self.tasks = [
            asyncio.create_task(self.stt_loop()),
            asyncio.create_task(self.llm_loop()),
            asyncio.create_task(self.tts_loop()),
        ]

    async def stop(self):

        # first flush then stop loop

        # flush buffers
        await self.audio_in_q.put(None)
        await self.response_queue.put(None)

        # stop processing loops
        self.stt.running = False
        self.llm.running = False
        self.tts.running = False

        for t in self.tasks:
            t.cancel()

        # await cancelled task to avoid warnings
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def stt_loop(self):

        try:
            user_query = ""
            async for message in self.stt.stream():
                if message.get("type") == "speech_start":
                    # stop both tts playback and llm generation
                    self.user_speaking.set()
                    self.llm.interrupt_event.set()

                elif message.get("type") == "speech_end":
                    self.user_speaking.clear()
                    self.llm.interrupt_event.clear()

                elif message.get("type") == "transcript":
                    transcript = message.get("text", "")

                    commit_trigger = next(
                        (s for s in settings.COMMIT_WORDS if transcript.endswith(s)),
                        None,
                    )

                    # if submit word triggered remove suffix, append transcript, push, empty, else just append
                    if commit_trigger:
                        user_query += transcript.removesuffix(commit_trigger)
                        await self.text_queue.put(user_query)
                        user_query = ""
                    else:
                        user_query += transcript

        except asyncio.CancelledError:
            raise

    async def llm_loop(self):

        try:
            async for text_chunk in self.llm.stream():
                await self.response_queue.put(text_chunk)

        except asyncio.CancelledError:
            raise

    async def tts_loop(self):

        try:
            async for audio_chunk in self.tts.stream():
                if self.user_speaking.is_set():
                    while not self.response_queue.empty():
                        self.response_queue.get_nowait()
                    continue

                await self.audio_out_track.push(audio_chunk)

        except asyncio.CancelledError:
            raise
