"""FastAPI application entrypoint for Skin Cancer AI Platform API."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from backend.app.api.v1.router import api_v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import configure_platform_logging
from backend.app.database.base import Base, init_database
from backend.app.database.seed import seed_platform_defaults
from backend.app.middleware.security import (
    SecurityAndRequestContextMiddleware,
    register_exception_handlers,
)
from backend.app.services.inference.service import PlatformInferenceManager
from backend.app.services.optimization.service import OptimizationPlatformService
from backend.app.services.preprocessing.service import ImageProcessingService
from backend.app.services.usage.service import RateLimiterService


API_DESCRIPTION = """
## Skin Cancer AI Platform API (`/api/v1`)

Developer-facing & research-grade REST platform built directly atop `skin_cancer_pipeline/`.

### Authentication (`Bearer` JWT or API Key)
1. **JWT Access Token:** Register at `POST /api/v1/auth/register` and sign in at `POST /api/v1/auth/login`.
2. **Developer API Key:** Generate a key via `POST /api/v1/api-keys` (plaintext key returned **once** with identifiable `skc_live_` prefix).
3. Send either credential as `Authorization: Bearer <token_or_api_key>`.

### Rate Limiting & Quotas
- Responses carry `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset`.
- Exceeding minute rate limits, concurrency bounds, or monthly subscription quotas (`FREE`, `DEVELOPER`, `RESEARCH`, `ENTERPRISE`) returns **HTTP `429`** with `Retry-After`.

### Verified Models & Academic Disclaimer
- Only checkpoints that pass SHA-256 checksum & runtime verification are exposed as `available`.
- Unverified/missing research tracks appear with explicit `unavailable` status when requested.
- **Not for Clinical Diagnosis:** Predictions reflect experimental research weights only.
"""


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or get_settings()
    settings.validate_production_security()
    configure_platform_logging(settings.log_level)

    repo_root_str = str(Path(settings.repo_root).resolve())
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    engine, session_factory = init_database(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.database_url.startswith("sqlite"):
            Base.metadata.create_all(bind=engine)
        with session_factory() as db:
            seed_platform_defaults(db, settings)
        yield
        engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=API_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.inference_manager = PlatformInferenceManager(settings)
    app.state.image_service = ImageProcessingService(settings)
    app.state.optimization_service = OptimizationPlatformService(settings, session_factory)
    app.state.rate_limiter = RateLimiterService(settings)

    app.add_middleware(SecurityAndRequestContextMiddleware)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[h.strip() for h in settings.allowed_hosts.split(",") if h.strip()] or ["*"],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID", "X-Webhook-Signature"],
    )

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
