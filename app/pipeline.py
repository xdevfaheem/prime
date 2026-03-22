import asyncio
import base64
import fractions

import av
import numpy as np
from aiortc.mediastreams import AudioStreamTrack
from loguru import logger

from app.core.config import settings
from app.services.llm import LLM
from app.services.stt import STT
from app.services.tts import TTS

OPUS_FRAME_SAMPLES = 960  # 20ms @ 48kHz — the only frame size aiortc/Opus accepts


class AgentAudioTrack(AudioStreamTrack):
    def __init__(self):
        super().__init__()
        # Queue holds exactly-960-sample frames ready for aiortc
        self.track_q: asyncio.Queue[av.AudioFrame] = asyncio.Queue(maxsize=150)

        # Resampler: 24kHz TTS output -> 48kHz WebRTC
        self._resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=settings.WEBRTC_SAMPLE_RATE,
        )

        # PCM buffer accumulates resampled 48kHz samples until we have 960
        self._pcm_buffer = np.empty(0, dtype=np.int16)

        self.samples_sent = 0
        self.samples_in = 0

    async def recv(self) -> av.AudioFrame:
        frame = await self.track_q.get()
        return frame

    def clear_audio(self):
        """Flush PCM buffer and drain track queue — call on barge-in."""
        self._pcm_buffer = np.empty(0, dtype=np.int16)
        try:
            while True:
                self.track_q.get_nowait()
        except asyncio.QueueEmpty:
            pass

    def _push_audio_frame(self, frame):
        while True:
            try:
                self.track_q.put_nowait(frame)
                return
            except asyncio.QueueFull:
                try:
                    self.track_q.get_nowait()  # evict oldest to stay live
                except asyncio.QueueEmpty:
                    pass

    def _enqueue_pcm(self, samples: np.ndarray):
        """Buffer 48kHz mono int16 samples and emit 960-sample frames."""
        self._pcm_buffer = np.concatenate((self._pcm_buffer, samples))

        while len(self._pcm_buffer) >= OPUS_FRAME_SAMPLES:
            chunk = self._pcm_buffer[:OPUS_FRAME_SAMPLES]
            self._pcm_buffer = self._pcm_buffer[OPUS_FRAME_SAMPLES:]

            frame = av.AudioFrame.from_ndarray(
                chunk.reshape(1, -1), format="s16", layout="mono"
            )
            frame.sample_rate = settings.WEBRTC_SAMPLE_RATE
            frame.time_base = fractions.Fraction(1, settings.WEBRTC_SAMPLE_RATE)
            frame.pts = self.samples_sent

            self.samples_sent += OPUS_FRAME_SAMPLES
            self._push_audio_frame(frame)

    async def push(self, b64_audio: str):
        pcm_bytes = base64.b64decode(b64_audio)
        samples_array = np.frombuffer(pcm_bytes, dtype=np.int16)

        in_frame = av.AudioFrame.from_ndarray(
            samples_array.reshape(1, -1), format="s16", layout="mono"
        )
        in_frame.sample_rate = settings.SARVAM_TTS_SAMPLE_RATE
        in_frame.pts = self.samples_in
        in_frame.time_base = fractions.Fraction(1, settings.SARVAM_TTS_SAMPLE_RATE)

        # logger.debug(
        #     f"TTS frame in: {in_frame.samples} samples @ {in_frame.sample_rate}"
        # )
        self.samples_in += in_frame.samples

        for out_frame in self._resampler.resample(in_frame):
            resampled = out_frame.to_ndarray().flatten()
            # logger.debug(
            #     f"TTS resampled: {len(resampled)} samples @ {settings.WEBRTC_SAMPLE_RATE}"
            # )
            self._enqueue_pcm(resampled)


def _find_commit_trigger(transcript: str, commit_words: list[str]) -> str | None:
    lower = transcript.lower().rstrip()
    for word in commit_words:
        if lower.endswith(word):
            prefix_len = len(lower) - len(word)
            if prefix_len == 0 or not lower[prefix_len - 1].isalnum():
                return word
    return None


def _make_task_guard(name: str):
    """
    done-callback that logs loudly when a pipeline task dies unexpectedly.
    Attach to every asyncio.create_task() call so silent crashes are visible.
    """

    def _cb(task: asyncio.Task):
        if task.cancelled():
            return  # normal shutdown
        exc = task.exception()
        if exc is not None:
            logger.error(f"[Pipeline] Task '{name}' died with exception: {exc!r}")

    return _cb


class AgentPipeline:
    def __init__(self, out_track: AgentAudioTrack):
        self.audio_out_track = out_track

        # queues
        self.audio_in_q = asyncio.Queue(maxsize=600)
        self.text_queue = asyncio.Queue(maxsize=50)
        self.response_queue = asyncio.Queue(maxsize=100)

        # barge-in (interruption)
        self.user_speaking = asyncio.Event()

        # services
        self.stt = STT(self.audio_in_q)
        self.llm = LLM(self.text_queue)
        self.tts = TTS(self.response_queue)

        self.tasks = []

    async def start(self):
        logger.info("Starting Pipeline process")

        names = ["stt_loop", "llm_loop", "tts_loop"]
        coros = [self.stt_loop(), self.llm_loop(), self.tts_loop()]

        self.tasks = []
        for name, coro in zip(names, coros):
            t = asyncio.create_task(coro, name=name)
            t.add_done_callback(_make_task_guard(name))
            self.tasks.append(t)

    async def _start(self):

        logger.info("Starting Pipeline process")

        self.tasks = [
            asyncio.create_task(self.stt_loop()),
            asyncio.create_task(self.llm_loop()),
            asyncio.create_task(self.tts_loop()),
        ]

    async def stop(self):

        if not self.tasks:
            return

        # stop processing loops
        self.stt.running = False
        self.llm.running = False
        self.tts.running = False

        for t in self.tasks:
            t.cancel()

        # await cancelled task to avoid warnings
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []

    async def stt_loop(self):

        logger.info("Starting STT Loop")

        try:
            user_query = ""
            async for message in self.stt.stream():
                if message.type == "events":
                    signal = message.data.signal_type

                    if signal == "START_SPEECH":
                        logger.info("[STT]: User started speaking")
                        self.user_speaking.set()

                    elif signal == "END_SPEECH":
                        logger.info("[STT]: User stopped speaking")
                        self.user_speaking.clear()

                elif message.type == "data":
                    transcript = message.data.transcript.strip()
                    if not transcript.strip():
                        continue

                    logger.info(f"[STT]: User Said: {transcript}")

                    commit_trigger = _find_commit_trigger(
                        transcript, settings.COMMIT_WORDS
                    )
                    if commit_trigger:
                        clean = transcript[
                            : len(transcript) - len(commit_trigger)
                        ].strip()
                        if clean:
                            user_query += " " + clean
                        final_query = user_query.strip()
                        if final_query:
                            await self.text_queue.put(final_query)
                        user_query = ""
                    else:
                        user_query += " " + transcript
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[STT Loop]: Unexpected error — loop is dead")
            raise

    async def llm_loop(self):

        logger.info("Starting LLM Loop")

        try:
            async for text_chunk in self.llm.stream():
                await self.response_queue.put(text_chunk)
                logger.info(f"[LLM]: Generated Chunk: {text_chunk}")

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[LLM Loop]: Unexpected error — loop is dead")
            raise

    async def tts_loop(self):

        logger.info("Starting TTS Loop")

        try:
            async for audio_chunk in self.tts.stream():
                await self.audio_out_track.push(audio_chunk)

        except asyncio.CancelledError:
            raise

        except Exception:
            logger.exception("[TTS Loop]: Unexpected error — loop is dead")
            raise
