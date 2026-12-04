"""Structured logging utilities supporting human-readable and JSON log formatting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional


class JsonLogFormatter(logging.Formatter):
    """Serialize log records as single-line JSON objects for structured inspection."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    level: str | int = "INFO",
    log_file: Optional[str | Path] = None,
    json_format: bool = False,
) -> logging.Logger:
    """Configure the root `skin_cancer_pipeline` logger idempotently."""
    logger = logging.getLogger("skin_cancer_pipeline")
    resolved_level = (
        getattr(logging, level.upper(), logging.INFO)
        if isinstance(level, str)
        else int(level)
    )
    logger.setLevel(resolved_level)
    logger.handlers.clear()
    logger.propagate = False

    formatter: logging.Formatter
    if json_format:
        formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(resolved_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `skin_cancer_pipeline` namespace."""
    root = logging.getLogger("skin_cancer_pipeline")
    if not root.handlers:
        configure_logging()
    return logging.getLogger(name)
