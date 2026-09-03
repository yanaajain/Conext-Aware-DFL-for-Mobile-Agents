"""Logging setup for guide-readable simulation logs."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(log_path: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure root logger with console and file handlers."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("location_dfl")
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    """Return the project logger."""
    return logging.getLogger("location_dfl")
