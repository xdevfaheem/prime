import os

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_ignore_empty=True,
        env_file=".env",
        extra="ignore",
        case_sensitive=True,
    )

    SERVER_HOST: str = "http://localhost"
    SERVER_PORT: int = 5555

    LLM_ID: str
    LLM_API_KEY: str

    INPUT_SAMPLE_RATE: int = 16000
    OUTPUT_SAMPLE_RATE: int = 24000  # sarvam's max, either way it would be converted to 48 by webrtc internally

    SARVAM_API_KEY: str
    SOURCE_LANG: str = "en-IN"
    TARGET_LANG: str = "en-IN"

    COMMIT_WORDS: list[str] = ["over", "go"]
    LOG_DIR: str = "logs"

    @model_validator(mode="after")
    def validation(self) -> "AppSettings":
        os.makedirs(self.LOG_DIR, exist_ok=True)
        return self


# singleton init (fail fast if any missing)
settings = AppSettings()
