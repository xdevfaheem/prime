"""Real-time speech enhancement + VAD using the ai-coustics SDK."""

import aic_sdk as aic
import numpy as np
from loguru import logger

from app.core.config import settings

MODEL_ID = "quail-vf-2.0-l-16khz"
MODEL_DIR = settings.MODELS_DIR_PATH / "aic"
MODEL_DIR.parent.mkdir(exist_ok=True)


class SpeechEnhancer:
    def __init__(
        self,
        sample_rate: int,
        block_size: int,  # frames per chunk (INPUT_AUDIO_BLOCK_SIZE)
    ):

        self.sample_rate = sample_rate
        self.num_frames = block_size
        self.processor: aic.ProcessorAsync | None = None
        self.vad_ctx: aic.VadContext | None = None

    async def load(self):

        logger.info(
            f"[Enhancer]: Downloading/loading and setting up the model '{MODEL_ID}' ..."
        )
        model_path = await aic.Model.download_async(MODEL_ID, str(MODEL_DIR))
        model = aic.Model.from_file(model_path)

        # Mono microphone → 1 channel
        self.config = aic.ProcessorConfig.optimal(
            model,
            sample_rate=self.sample_rate,
            num_frames=self.num_frames,
            num_channels=1,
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
            aic.VadParameter.SpeechHoldDuration, settings.VAD_SPEECH_HOLD_S
        )
        self.vad_ctx.set_parameter(
            aic.VadParameter.MinimumSpeechDuration, settings.VAD_MIN_SPEECH_S
        )
        logger.info("[Enhancer]: Loaded")

    async def enhance(self, raw_pcm: bytes) -> bytes:
        try:
            samples = np.frombuffer(raw_pcm, dtype=np.float32).reshape(1, -1)
            enhanced_samples = await self.processor.process_async(samples)

            enhanced_int16 = (np.clip(enhanced_samples, -1.0, 1.0) * 32767).astype(
                np.int16
            )
            return enhanced_int16.tobytes()  # , self.vad_ctx.is_speech_detected()

        except Exception as e:
            logger.error(f"[Enhancer]: process() error: {e}")
