"""API v1 router assembling all platform service routes."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.v1.endpoints import (
    admin,
    api_keys,
    auth,
    health,
    image_processing,
    models,
    optimization,
    predictions,
    research,
    subscriptions,
    usage,
    users,
)


api_v1_router = APIRouter()
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(users.router)
api_v1_router.include_router(api_keys.router)
api_v1_router.include_router(models.router)
api_v1_router.include_router(predictions.router)
api_v1_router.include_router(image_processing.router)
api_v1_router.include_router(optimization.router)
api_v1_router.include_router(research.router)
api_v1_router.include_router(usage.router)
api_v1_router.include_router(subscriptions.router)
api_v1_router.include_router(admin.router)
