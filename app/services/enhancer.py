"""Real-time speech enhancement + VAD using the ai-coustics SDK."""

import asyncio

import aic_sdk as aic
import numpy as np
from loguru import logger

from app.core.config import settings

MODEL_ID = "quail-vf-2.1-s-16khz"
MODEL_DIR = settings.MODELS_DIR_PATH / "aic"
MODEL_DIR.parent.mkdir(exist_ok=True)


class SpeechEnhancer:
    def __init__(self, q: asyncio.Queue[np.ndarray]):

        self.q = q
        self.processor: aic.ProcessorAsync | None = None
        self.vad_ctx: aic.VadContext | None = None
        self.running = True

    async def load(self):

        logger.info(
            f"[Enhancer]: Downloading/loading and setting up the model '{MODEL_ID}' ..."
        )
        model_path = await aic.Model.download_async(MODEL_ID, str(MODEL_DIR))
        model = aic.Model.from_file(model_path)

        # Mono microphone → 1 channel
        self.config = aic.ProcessorConfig.optimal(
            model,
            sample_rate=settings.PIPELINE_INPUT_SAMPLE_RATE,
            num_frames=settings.PIPELINE_INPUT_NUM_FRAMES,
            num_channels=1,
            allow_variable_frames=True,
        )
        logger.debug(f"[Enhancer] Config: {self.config}")

        self.processor = aic.ProcessorAsync(model, settings.AIC_API_KEY)
        await self.processor.initialize_async(self.config)

        proc_ctx = self.processor.get_processor_context()
        proc_ctx.set_parameter(
            aic.ProcessorParameter.EnhancementLevel,
            settings.AUDIO_ENHANCEMENT_LEVEL,
        )

        self.vad_ctx = self.processor.get_vad_context()
        self.vad_ctx.set_parameter(
            aic.VadParameter.Sensitivity, settings.VAD_SENSITIVITY
        )
        self.vad_ctx.set_parameter(
            aic.VadParameter.SpeechHoldDuration, settings.VAD_SPEECH_HOLD_MS
        )
        self.vad_ctx.set_parameter(
            aic.VadParameter.MinimumSpeechDuration, settings.VAD_MIN_SPEECH_MS
        )
        logger.info("[Enhancer]: Loaded")

    async def enhance(self, samples: np.ndarray) -> bytes:
        try:
            enhanced_samples = await self.processor.process_async(samples)
            return enhanced_samples, self.vad_ctx.is_speech_detected()

        except Exception as e:
            logger.error(f"[Enhancer]: process() error: {e}")

    async def stream(self) -> tuple[np.ndarray, bool]:
        await self.load()

        while self.running:
            chunk = await self.q.get()
            yield await self.enhance(chunk)
