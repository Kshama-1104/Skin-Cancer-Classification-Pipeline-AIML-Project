"""Authentication endpoints: registration, login, refresh, logout, email verify, password reset."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, get_current_principal, get_db, get_settings_dep
from backend.app.core.config import Settings
from backend.app.schemas.auth import (
    EmailVerificationConfirmRequest,
    LogoutRequest,
    PasswordResetConfirmRequest,
    PasswordResetRequest,
    RefreshTokenRequest,
    TokenIssuanceResponse,
    TokenPairResponse,
    UserLoginRequest,
    UserProfileResponse,
    UserRegisterRequest,
)
from backend.app.services.auth_service import AuthService
from backend.app.services.usage.service import resolve_effective_plan


router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserProfileResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: UserRegisterRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> UserProfileResponse:
    """Register a new developer or researcher account with Argon2id password hashing."""
    user, _ = AuthService.register_user(
        db,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
        role_name=payload.role,
        settings=settings,
    )
    plan = resolve_effective_plan(db, user_id=user.id, api_key=None)
    return UserProfileResponse(
        id=user.public_id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.name,
        status=user.status,
        is_active=user.is_active,
        is_verified=user.is_verified,
        subscription_plan=plan.code,
        created_at=user.created_at,
    )


@router.post("/login", response_model=TokenPairResponse)
def login(
    payload: UserLoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> TokenPairResponse:
    """Authenticate credentials and issue JWT access + refresh tokens."""
    tokens = AuthService.login(db, email=payload.email, password=payload.password, settings=settings)
    return TokenPairResponse(**tokens)


@router.post("/refresh", response_model=TokenPairResponse)
def refresh_tokens(
    payload: RefreshTokenRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> TokenPairResponse:
    """Rotate refresh token cleanly (revoking previous refresh JTI) and issue new pair."""
    tokens = AuthService.refresh(db, refresh_token=payload.refresh_token, settings=settings)
    return TokenPairResponse(**tokens)


@router.post("/logout", status_code=status.HTTP_200_OK)
def logout(
    payload: LogoutRequest = LogoutRequest(),
    principal: AuthPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> dict:
    """Revoke current access token (and optional refresh token) immediately."""
    AuthService.logout(
        db,
        access_token=principal.raw_token if principal.auth_method == "jwt" else None,
        refresh_token=payload.refresh_token,
        user=principal.user,
        settings=settings,
    )
    return {"message": "Logged out and tokens revoked."}


@router.post("/verify-email/request", response_model=TokenIssuanceResponse)
def request_email_verification(
    principal: AuthPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> TokenIssuanceResponse:
    """Issue a one-time hashed verification token (returned only outside production)."""
    raw_tok = AuthService.issue_email_verification(db, user=principal.user)
    return TokenIssuanceResponse(
        message="Verification token issued.",
        token_dispatched=True,
        verification_token=None if settings.app_env == "production" else raw_tok,
    )


@router.post("/verify-email/confirm", response_model=UserProfileResponse)
def confirm_email_verification(
    payload: EmailVerificationConfirmRequest,
    db: Session = Depends(get_db),
) -> UserProfileResponse:
    user = AuthService.confirm_email_verification(db, raw_token=payload.token)
    plan = resolve_effective_plan(db, user_id=user.id, api_key=None)
    return UserProfileResponse(
        id=user.public_id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.name,
        status=user.status,
        is_active=user.is_active,
        is_verified=user.is_verified,
        subscription_plan=plan.code,
        created_at=user.created_at,
    )


@router.post("/password-reset/request", response_model=TokenIssuanceResponse)
def request_password_reset(
    payload: PasswordResetRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> TokenIssuanceResponse:
    """Request a time-limited password reset token without leaking email existence."""
    raw_tok = AuthService.request_password_reset(db, email=payload.email)
    return TokenIssuanceResponse(
        message="If the account exists, a password reset token has been generated.",
        token_dispatched=bool(raw_tok),
        verification_token=None if settings.app_env == "production" else raw_tok,
    )


@router.post("/password-reset/confirm", status_code=status.HTTP_200_OK)
def confirm_password_reset(
    payload: PasswordResetConfirmRequest,
    db: Session = Depends(get_db),
) -> dict:
    AuthService.confirm_password_reset(db, raw_token=payload.token, new_password=payload.new_password)
    return {"message": "Password reset successful."}
