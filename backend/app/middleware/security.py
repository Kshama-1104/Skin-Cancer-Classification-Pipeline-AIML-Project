"""OWASP security headers, request ID correlation, and exception sanitization."""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.core.exceptions import PlatformError
from backend.app.core.logging import get_platform_logger


LOGGER = get_platform_logger("backend.middleware")


class SecurityAndRequestContextMiddleware(BaseHTTPMiddleware):
    """Injects request IDs, OWASP headers, and rate-limit headers cleanly on all responses."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if not request.url.path.endswith(("/docs", "/redoc")):
            response.headers["Cache-Control"] = "no-store"

        rl = getattr(request.state, "rate_limit", None)
        if rl is not None:
            response.headers["X-RateLimit-Limit"] = str(rl.limit)
            response.headers["X-RateLimit-Remaining"] = str(rl.remaining)
            response.headers["X-RateLimit-Reset"] = str(rl.reset_epoch)
        return response


def register_exception_handlers(app: FastAPI) -> None:
    """Ensure all domain and unexpected errors serialize safely without leaking traces."""

    @app.exception_handler(PlatformError)
    async def handle_platform_error(request: Request, exc: PlatformError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        payload = {
            "error": exc.message,
            "code": exc.error_code,
            "request_id": request_id,
        }
        if exc.details:
            payload["details"] = exc.details
        headers = {"X-Request-ID": request_id}
        headers.update(exc.headers or {})
        return JSONResponse(status_code=exc.status_code, content=payload, headers=headers)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        LOGGER.exception("Unhandled error for request_id=%s: %s", request_id, exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "code": "internal_server_error",
                "request_id": request_id,
            },
            headers={"X-Request-ID": request_id},
        )
