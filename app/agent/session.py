import json
from pathlib import Path

from loguru import logger

from app.core.config import settings


class SessionManager:
    """Persist Conversation across session"""

    def __init__(self, user_id: str = "default"):
        self.path = Path(settings.WORKSPACE_DIR_PATH) / f"{user_id}_session.jsonl"

    def load(self, max_messages: int = 50) -> list[dict]:
        """Load conversation history, returning at most max_messages entries."""
        if not self.path.exists():
            return []

        messages: list[dict] = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning(f"[Session]: Skipping corrupt line in {self.path}")

        # Keep only the tail to bound context window on restore.
        if len(messages) > max_messages:
            messages = messages[-max_messages:]

        logger.info(f"[Session]: Loaded {len(messages)} messages from {self.path}")
        return messages

    def append(self, message: dict) -> None:
        """Append one message to the JSONL file."""
        with open(self.path, "a") as f:
            f.write(json.dumps(message) + "\n")

    def clear(self) -> None:
        """Delete session history (e.g. on /new command)."""
        if self.path.exists():
            self.path.unlink()
            logger.info("[Session]: Cleared.")
