"""Structured domain exceptions for the Skin Cancer AI Platform API."""

from __future__ import annotations

from typing import Any, Dict, Optional


class PlatformError(Exception):
    """Base error carrying safe external HTTP status and machine-readable code."""

    status_code: int = 400
    error_code: str = "platform_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        error_code: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.message = message
        self.headers = headers or {}
        self.details = details or {}


class AuthenticationError(PlatformError):
    status_code = 401
    error_code = "authentication_failed"


class AuthorizationError(PlatformError):
    status_code = 403
    error_code = "forbidden"


class NotFoundError(PlatformError):
    status_code = 404
    error_code = "not_found"


class ConflictError(PlatformError):
    status_code = 409
    error_code = "conflict"


class ValidationPlatformError(PlatformError):
    status_code = 422
    error_code = "validation_error"


class PayloadTooLargeError(PlatformError):
    status_code = 413
    error_code = "payload_too_large"


class RateLimitExceededError(PlatformError):
    status_code = 429
    error_code = "rate_limit_exceeded"


class QuotaExceededError(PlatformError):
    status_code = 429
    error_code = "quota_exceeded"


class ModelUnavailableError(PlatformError):
    status_code = 503
    error_code = "model_unavailable"


class TimeoutPlatformError(PlatformError):
    status_code = 504
    error_code = "request_timeout"
