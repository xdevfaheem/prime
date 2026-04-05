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

    USER_ID: str = "prime_user"

    LLM_ID: str
    LLM_API_KEY: str

    INPUT_AUDIO_SAMPLE_RATE: int = 16000
    INPUT_AUDIO_FRAME_DURATION_MS: int = 256

    @computed_field()
    def INPUT_AUDIO_BLOCK_SIZE(self) -> int:
        return int(
            self.INPUT_AUDIO_SAMPLE_RATE * self.INPUT_AUDIO_FRAME_DURATION_MS / 1000
        )

    OUTPUT_AUDIO_SAMPLE_RATE: int = 16000

    SARVAM_API_KEY: str
    SMALLEST_API_KEY: str
    MEM0_API_KEY: str
    TAVILY_API_KEY: str

    WORKSPACE_DIR_PATH: str
    AGENT_MAX_ITERATION: int
    AGENT_MAX_MESSAGES: int

    SOURCE_LANG: str
    TARGET_LANG: str

    TTS_VOICE_ID: str

    WAKE_WORDS: str
    COMMIT_WORDS: list[str]
    STOP_WORDS: list[str]

    INTERRUPTION_TIMEOUT: int
    COMMIT_TIMEOUT: int

    LOG_DIR: str = "logs"

    @model_validator(mode="after")
    def validation(self) -> "AppSettings":
        os.makedirs(self.LOG_DIR, exist_ok=True)
        return self


# singleton init (fail fast if any missing)
settings = AppSettings()
