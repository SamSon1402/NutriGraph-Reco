"""Loguru-based logger configuration."""
from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger as _logger


def get_logger(name: str = "nutrigraph", log_dir: str | Path | None = None):
    _logger.remove()
    _logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | <cyan>{name}</cyan> | {message}",
        level="INFO",
    )
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        _logger.add(log_dir / f"{name}.log", rotation="50 MB", retention=5, level="DEBUG")
    return _logger.bind(name=name)
