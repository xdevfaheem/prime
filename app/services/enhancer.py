import asyncio
from collections.abc import AsyncGenerator

import aic_sdk as aic
import numpy as np
from loguru import logger

from app.core.config import settings

MODEL_DIR = settings.MODELS_DIR_PATH / "aic"


class SpeechEnhancer:
    def __init__(self, q: asyncio.Queue[np.ndarray]):
        self.q = q

    async def load(self):
        logger.info("[Enhancer]: Loading...")
        model_path = await aic.Model.download_async(settings.AIC_MODEL_ID, MODEL_DIR)
        model = aic.Model.from_file(model_path)

        # Mono microphone → 1 channel
        audio_config = aic.AudioConfig.optimal(
            model,
            sample_rate=settings.PIPELINE_INPUT_SAMPLE_RATE,
            block_size=settings.PIPELINE_INPUT_NUM_FRAMES,
            variable_block_size=True,
        )

        self.processor = aic.Enhancer(model, settings.AIC_API_KEY)
        self.processor.initialize(audio_config)

        self.processor.get_context().set_parameter(
            aic.EnhancerParameter.EnhancementLevel,
            settings.AUDIO_ENHANCEMENT_LEVEL,
        )

        self.vad_ctx = self.processor.get_energy_vad_context()
        self.vad_ctx.set_parameter(
            aic.VadParameter.Sensitivity, settings.VAD_SENSITIVITY
        )
        self.vad_ctx.set_parameter(
            aic.VadParameter.SpeechHoldDuration, settings.VAD_SPEECH_HOLD_S
        )
        self.vad_ctx.set_parameter(
            aic.VadParameter.MinimumSpeechDuration, settings.VAD_MIN_SPEECH_S
        )
        logger.info(f"[Enhancer]: Loaded ({model.get_id()})")

    async def enhance(self, samples: np.ndarray) -> tuple[np.ndarray, bool] | None:
        try:
            block = np.asarray(samples, dtype=np.float32).reshape(-1)
            enhanced_samples = await asyncio.to_thread(self.processor.process, block)
            return enhanced_samples, self.vad_ctx.is_speech_detected()
        except Exception as e:
            logger.error(f"[Enhancer]: process() error: {e}")
            return None

    async def stream(self) -> AsyncGenerator[tuple[np.ndarray, bool], None]:
        while True:
            chunk = await self.q.get()
            result = await self.enhance(chunk)
            if result is not None:
                yield result
