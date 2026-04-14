from pathlib import Path

from pydantic import computed_field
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

    SOURCE_LANG: str
    TARGET_LANG: str

    TTS_MODEL_ID: str
    TTS_VOICE_ID: str

    INPUT_AUDIO_SAMPLE_RATE: int = 16000
    INPUT_AUDIO_FRAME_DURATION_MS: int = 256
    OUTPUT_AUDIO_SAMPLE_RATE: int = 16000

    SARVAM_API_KEY: str
    SMALLEST_API_KEY: str
    MEM0_API_KEY: str
    TAVILY_API_KEY: str
    AIC_API_KEY: str

    COMPOSIO_API_KEY: str
    COMPOSIO_USER_ID: str
    COMPOSIO_TOOLKITS_WITH_VERSIONS: dict[str, str] = {}

    AGENT_MAX_ITERATION: int
    AGENT_MAX_MESSAGES: int

    WAKE_WORD: str
    STOP_WORDS: list[str]

    INTERRUPTION_TIMEOUT: int
    COMMIT_TIMEOUT: int

    # vad params, see docs.ai-coustics.com/guides/voice-activity-detection#vad-parameters
    VAD_SENSITIVITY: int = 6
    VAD_SPEECH_HOLD_S: float = 0.20
    VAD_MIN_SPEECH_S: float = 0.05

    # enhancement aggressiveness, see docs.ai-coustics.com/guides/speech-enhancement-for-asr
    AUDIO_ENHANCEMENT_LEVEL: float = 0.5

    ESP32_IP: str

    WORKSPACE_DIR: str = ".prime"
    LOGS_DIR: str = "logs"
    MODELS_DIR: str = "models"

    @computed_field()
    def INPUT_AUDIO_NUM_FRAMES(self) -> int:
        return int(
            self.INPUT_AUDIO_SAMPLE_RATE * self.INPUT_AUDIO_FRAME_DURATION_MS / 1000
        )

    @computed_field()
    @property
    def WORKSPACE_DIR_PATH(self) -> Path:
        return Path(self.WORKSPACE_DIR)

    @computed_field()
    @property
    def MODELS_DIR_PATH(self) -> Path:
        return Path(self.MODELS_DIR)

    @computed_field()
    @property
    def LOGS_DIR_PATH(self) -> Path:
        return Path(self.LOGS_DIR)


# singleton init (fail fast if any missing)
settings = AppSettings()
