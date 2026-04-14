import asyncio

from loguru import logger
from supertonic import TTS as SupertonicTTS

from app.core.config import settings


class TTS:
    def __init__(self, response_q: asyncio.Queue[str | None]):
        self.text_q = response_q
        self.running = True
        self.interrupt = False

    async def stream(self):
        logger.info(f"[TTS]: Loading Model {settings.TTS_MODEL_ID}")
        tts_model = SupertonicTTS(
            settings.TTS_MODEL_ID,
            model_dir=settings.MODELS_DIR_PATH / "tts",
            auto_download=True,
        )
        text_processor = tts_model.model.text_processor
        style = tts_model.get_voice_style(settings.TTS_VOICE_ID)
        logger.info("[TTS]: Loaded")

        while self.running:
            text = await self.text_q.get()
            if text:
                # validate text could be synthesized
                is_valid, unsupported = text_processor.validate_text(text)
                if not is_valid:
                    logger.debug(
                        f"[TTS]: unsupported characters detected in text to be synthesized, {unsupported}. Will remove them."
                    )
                    # remove all unsupported char
                    for char in unsupported:
                        text = text.replace(char, "")

                audio, _ = await asyncio.to_thread(
                    tts_model.synthesize,
                    text,
                    voice_style=style,
                    total_steps=4,
                    speed=1.7,
                )
                if not self.interrupt:
                    yield audio.squeeze().tobytes()

            else:
                yield None  # EOS pass-through
