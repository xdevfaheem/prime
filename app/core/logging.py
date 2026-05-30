import sys

from loguru import logger

from app.core.config import settings


def setup():
    """Setup Logger"""

    logger.remove()

    # Console output
    logger.add(
        sys.stdout,
        level="DEBUG",
        enqueue=True,
        format="<green>{time:DD-MM-YYYY HH:mm:ss}</green> | "
        "<level>{level}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
        "- <level>{message}</level>",
    )

    # File logging
    logger.add(
        settings.LOGS_DIR_PATH / "app.log",
        level="DEBUG",
        enqueue=True,
        rotation="10 MB",
        retention="14 days",
        compression="zip",
        format="{time:DD-MM-YYYY HH:mm:ss} | {level} | {message}",
    )
