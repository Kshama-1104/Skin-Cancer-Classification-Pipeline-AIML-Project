"""Model registry endpoints exposing verified available models and explicit unavailable statuses."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, enforce_api_usage_and_limits, get_db, get_settings_dep
from backend.app.core.config import Settings
from backend.app.models.entities import ModelRegistryEntry
from backend.app.schemas.models import ModelRegistryResponse, ModelStatusResponse
from backend.app.services.model_registry.service import PlatformModelRegistryService


router = APIRouter(prefix="/models", tags=["Model Registry"])


def to_model_response(entry: ModelRegistryEntry) -> ModelRegistryResponse:
    return ModelRegistryResponse(
        model_id=entry.model_id,
        name=entry.name,
        architecture=entry.architecture,
        task_type=entry.task_type,
        supported_class_count=entry.supported_class_count,
        class_labels=list(entry.class_labels),
        framework=entry.framework,
        checkpoint_path=entry.checkpoint_path,
        sha256_checksum=entry.sha256_checksum,
        input_dimensions=dict(entry.input_dimensions),
        preprocess_config=dict(entry.preprocess_config),
        availability_status=entry.availability_status,
        unavailable_reason=entry.unavailable_reason,
        version=entry.version,
        is_default=entry.is_default,
        is_verified=entry.is_verified,
        metadata=dict(entry.metadata_json or {}),
        updated_at=entry.updated_at,
    )


@router.get("", response_model=List[ModelRegistryResponse])
def list_models(
    include_unavailable: bool = Query(
        default=False,
        description="Set true to also list unverified/missing research models with explicit unavailable status.",
    ),
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> List[ModelRegistryResponse]:
    del principal
    entries = PlatformModelRegistryService.list_models(db, include_unavailable=include_unavailable)
    return [to_model_response(e) for e in entries]


@router.get("/{model_id}", response_model=ModelRegistryResponse)
def get_model(
    model_id: str,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> ModelRegistryResponse:
    del principal
    entry = PlatformModelRegistryService.get_model(db, model_id=model_id)
    return to_model_response(entry)


@router.get("/{model_id}/status", response_model=ModelStatusResponse)
def get_model_status(
    model_id: str,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> ModelStatusResponse:
    del principal
    entry = PlatformModelRegistryService.get_model(db, model_id=model_id)
    info = PlatformModelRegistryService.inspect_live_status(entry, settings)
    return ModelStatusResponse(**info)
