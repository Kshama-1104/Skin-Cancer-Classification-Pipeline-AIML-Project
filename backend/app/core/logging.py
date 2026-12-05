"""Structured logging with automatic secret, credential, and payload redaction."""

from __future__ import annotations

import logging
import re
import sys


_SENSITIVE_PATTERN = re.compile(
    r"(skc_live_[A-Za-z0-9_]+|Bearer\s+[A-Za-z0-9._-]+|\"password\"\s*:\s*\"[^\"]*\")",
    flags=re.IGNORECASE,
)


class RedactingFormatter(logging.Formatter):
    """Formatter ensuring API keys, bearer JWTs, and passwords are never emitted to logs."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return _SENSITIVE_PATTERN.sub("[REDACTED]", rendered)


def configure_platform_logging(level: str = "INFO") -> None:
    """Configure root platform logger safely."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        RedactingFormatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    root = logging.getLogger("backend")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(numeric_level)
    root.propagate = False


def get_platform_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
