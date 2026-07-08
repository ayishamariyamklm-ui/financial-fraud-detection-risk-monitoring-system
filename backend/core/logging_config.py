"""Logging configuration."""

import sys
from pathlib import Path
from typing import Optional

import yaml
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = PROJECT_ROOT / "monitoring" / "logs"


def setup_logging(config_path: Optional[Path] = None) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        level="INFO",
        colorize=True,
    )
    logger.add(
        LOGS_DIR / "app.log", rotation="10 MB", retention="30 days", level="DEBUG"
    )
    logger.add(
        LOGS_DIR / "prediction.log",
        rotation="10 MB",
        retention="30 days",
        level="INFO",
        filter=lambda r: "prediction" in r["extra"],
    )
    logger.info("✅ Logging configured")


def get_logger(name: str):
    return logger.bind(name=name)
