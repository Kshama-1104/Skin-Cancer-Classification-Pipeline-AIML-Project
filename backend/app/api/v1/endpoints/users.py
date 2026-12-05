"""User profile endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, enforce_api_usage_and_limits, get_db
from backend.app.schemas.auth import UserProfileResponse, UserUpdateProfileRequest


router = APIRouter(prefix="/users", tags=["Users"])


@router.get("/me", response_model=UserProfileResponse)
def get_me(principal: AuthPrincipal = Depends(enforce_api_usage_and_limits)) -> UserProfileResponse:
    user = principal.user
    return UserProfileResponse(
        id=user.public_id,
        email=user.email,
        full_name=user.full_name,
        role=principal.role_name,
        status=user.status,
        is_active=user.is_active,
        is_verified=user.is_verified,
        subscription_plan=principal.plan.code,
        created_at=user.created_at,
    )


@router.patch("/me", response_model=UserProfileResponse)
def update_me(
    payload: UserUpdateProfileRequest,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> UserProfileResponse:
    user = principal.user
    user.full_name = payload.full_name.strip()
    db.flush()
    return UserProfileResponse(
        id=user.public_id,
        email=user.email,
        full_name=user.full_name,
        role=principal.role_name,
        status=user.status,
        is_active=user.is_active,
        is_verified=user.is_verified,
        subscription_plan=principal.plan.code,
        created_at=user.created_at,
    )
