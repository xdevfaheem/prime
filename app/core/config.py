import os

from pydantic import computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_ignore_empty=True,
        env_file=".env",
        extra="ignore",
        case_sensitive=True,
    )

    LLM_ID: str
    LLM_API_KEY: str

    WEBRTC_SAMPLE_RATE: int = 48000
    WEBRTC_FRAME_DURATION: float = 0.02

    @property
    @computed_field()
    def WEBRTC_BLOCK_SIZE(self) -> int:
        return int(self.WEBRTC_FRAME_DURATION * self.WEBRTC_SAMPLE_RATE)

    SARVAM_API_KEY: str
    SOURCE_LANG: str = "en-IN"
    TARGET_LANG: str = "en-IN"

    SARVAM_STT_SAMPLE_RATE: int = 16000
    SARVAM_TTS_SAMPLE_RATE: int = 24000  # sarvam's max, either way it would be converted to 48 by webrtc internally

    COMMIT_WORDS: list[str] = ["over.", "go."]
    LOG_DIR: str = "logs"

    @model_validator(mode="after")
    def validation(self) -> "AppSettings":
        os.makedirs(self.LOG_DIR, exist_ok=True)
        return self


# singleton init (fail fast if any missing)
settings = AppSettings()
