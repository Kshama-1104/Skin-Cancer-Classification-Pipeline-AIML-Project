"""Liveness and readiness health check endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db, get_settings_dep
from backend.app.core.config import Settings
from backend.app.repositories.platform_repos import ModelRepository
from backend.app.services.usage.service import RateLimiterService


router = APIRouter(prefix="/health", tags=["Health"])


@router.get("")
def liveness(settings: Settings = Depends(get_settings_dep)) -> dict:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/ready")
def readiness(request: Request, db: Session = Depends(get_db)) -> JSONResponse:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    available_models = ModelRepository.list_all(db, include_unavailable=False) if db_ok else []
    rl: RateLimiterService = request.app.state.rate_limiter
    redis_connected = rl._redis_client is not None
    ready = db_ok and len(available_models) > 0
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "ready": ready,
            "database": "connected" if db_ok else "error",
            "rate_limiter_backend": "redis" if redis_connected else "in_memory_fallback",
            "verified_available_models": len(available_models),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
