# backend/core/logging.py

import sys
from loguru import logger
from backend.core.config import settings


def setup_logging():
    logger.remove()  # Remove default handler

    logger.add(
        sys.stdout,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{line}</cyan> | "
            "{message}"
        ),
        colorize=True,
    )

    logger.add(
        "data/logs/rag_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="1 day",
        retention="7 days",
        format="{time} | {level} | {name}:{line} | {message}",
    )

    return logger


logger = setup_logging()