"""API key management endpoints (create once, list, rotate, revoke)."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, enforce_api_usage_and_limits, get_db, get_settings_dep
from backend.app.core.config import Settings
from backend.app.models.entities import APIKey
from backend.app.schemas.api_keys import (
    APIKeyCreatedResponse,
    APIKeyCreateRequest,
    APIKeySummaryResponse,
)
from backend.app.services.api_key_service import APIKeyService


router = APIRouter(prefix="/api-keys", tags=["API Keys"])


def _to_summary(rec: APIKey) -> APIKeySummaryResponse:
    return APIKeySummaryResponse(
        id=rec.public_id,
        name=rec.name,
        key_prefix=rec.key_prefix,
        plan_code=rec.plan.code if rec.plan else None,
        is_active=rec.is_active,
        usage_count=rec.usage_count,
        expires_at=rec.expires_at,
        last_used_at=rec.last_used_at,
        revoked_at=rec.revoked_at,
        created_at=rec.created_at,
    )


@router.post("", response_model=APIKeyCreatedResponse, status_code=status.HTTP_201_CREATED)
def create_api_key(
    payload: APIKeyCreateRequest,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> APIKeyCreatedResponse:
    """Create a cryptographically random API key; full secret is returned ONLY in this response."""
    rec, plaintext = APIKeyService.create_key(
        db,
        user=principal.user,
        name=payload.name,
        expires_in_days=payload.expires_in_days,
        settings=settings,
    )
    summary = _to_summary(rec)
    return APIKeyCreatedResponse(**summary.model_dump(), api_key=plaintext)


@router.get("", response_model=List[APIKeySummaryResponse])
def list_api_keys(
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> List[APIKeySummaryResponse]:
    """List owned API keys without ever exposing hashed secrets or full key strings."""
    return [_to_summary(k) for k in APIKeyService.list_keys(db, user=principal.user)]


@router.post("/{key_id}/rotate", response_model=APIKeyCreatedResponse)
def rotate_api_key(
    key_id: str,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> APIKeyCreatedResponse:
    """Atomically revoke the old key and issue a replacement key (full secret returned ONCE)."""
    rec, plaintext = APIKeyService.rotate_key(
        db,
        key_public_id=key_id,
        actor=principal.user,
        settings=settings,
    )
    summary = _to_summary(rec)
    return APIKeyCreatedResponse(**summary.model_dump(), api_key=plaintext)


@router.post("/{key_id}/revoke", response_model=APIKeySummaryResponse)
def revoke_api_key_post(
    key_id: str,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> APIKeySummaryResponse:
    rec = APIKeyService.revoke_key(
        db,
        key_public_id=key_id,
        actor=principal.user,
        is_admin=(principal.role_name == "admin"),
    )
    return _to_summary(rec)


@router.delete("/{key_id}", response_model=APIKeySummaryResponse)
def revoke_api_key_delete(
    key_id: str,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> APIKeySummaryResponse:
    rec = APIKeyService.revoke_key(
        db,
        key_public_id=key_id,
        actor=principal.user,
        is_admin=(principal.role_name == "admin"),
    )
    return _to_summary(rec)
