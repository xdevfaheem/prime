import sys

from loguru import logger

from app.core.config import settings


def setup():
    """Setup Logger"""

    logger.remove()

    # console output
    logger.add(
        sys.stdout,
        level="DEBUG",
        enqueue=True,
        format="<green>{time:DD-MM-YYYY HH:mm:ss}</green> | "
        "<level>{level}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
        "- <level>{message}</level>",
    )

    # file logging
    logger.add(
        settings.LOGS_DIR_PATH / "{time:DD-MM-YYYY}.log",
        level="DEBUG",
        enqueue=True,
        retention="15 days",
        format="{time:HH:mm:ss.SSS} | {level} | {message}",
    )
