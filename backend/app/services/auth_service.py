"""User authentication, Argon2id credentials, JWT lifecycle, email verification, and password reset."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional
import uuid

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    NotFoundError,
    ValidationPlatformError,
)
from backend.app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    generate_action_token,
    hash_action_token,
    hash_password,
    verify_password,
)
from backend.app.models.entities import User
from backend.app.repositories.platform_repos import SubscriptionRepository, UserRepository


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AuthService:
    """Service managing registration, login, token refresh/revocation, verification, and password resets."""

    @staticmethod
    def register_user(
        db: Session,
        *,
        email: str,
        password: str,
        full_name: str,
        role_name: str,
        settings: Settings,
        default_plan_code: str = "FREE",
    ) -> tuple[User, str]:
        if role_name not in ("developer", "researcher"):
            raise AuthorizationError("Self-registration is restricted to 'developer' or 'researcher' roles.")

        normalized_email = email.strip().lower()
        if UserRepository.get_by_email(db, normalized_email) is not None:
            raise ConflictError("An account with this email already exists.")

        role = UserRepository.get_role_by_name(db, role_name)
        if role is None:
            raise RuntimeError(f"Required role '{role_name}' is not seeded.")

        plan = SubscriptionRepository.get_plan_by_code(db, default_plan_code)
        if plan is None:
            raise RuntimeError(f"Default plan '{default_plan_code}' is not seeded.")

        raw_verif, hash_verif = generate_action_token()
        user = User(
            public_id=str(uuid.uuid4()),
            email=normalized_email,
            full_name=full_name.strip(),
            password_hash=hash_password(password),
            role_id=role.id,
            status="active",
            is_active=True,
            is_verified=False,
            verification_token_hash=hash_verif,
            verification_expires_at=_utcnow() + timedelta(hours=24),
        )
        db.add(user)
        db.flush()
        SubscriptionRepository.assign_plan(db, user_id=user.id, plan=plan)
        db.refresh(user)
        return user, raw_verif

    @staticmethod
    def login(db: Session, *, email: str, password: str, settings: Settings) -> dict:
        user = UserRepository.get_by_email(db, email)
        if user is None or not verify_password(password, user.password_hash):
            raise AuthenticationError("Invalid email or password.")
        if not user.is_active or user.status == "suspended":
            raise AuthorizationError("Account is disabled or suspended.")

        access_tok, _, _ = create_access_token(user.public_id, user.role.name, settings)
        refresh_tok, _, _ = create_refresh_token(user.public_id, user.role.name, settings)
        return {
            "access_token": access_tok,
            "refresh_token": refresh_tok,
            "token_type": "bearer",
            "expires_in_seconds": settings.access_token_expire_minutes * 60,
        }

    @staticmethod
    def refresh(db: Session, *, refresh_token: str, settings: Settings) -> dict:
        payload = decode_token(refresh_token, settings, expected_type="refresh")
        jti = str(payload["jti"])
        if UserRepository.is_token_revoked(db, jti):
            raise AuthenticationError("Refresh token has been revoked.")

        user = UserRepository.get_by_public_id(db, str(payload["sub"]))
        if user is None or not user.is_active or user.status == "suspended":
            raise AuthenticationError("User account is inactive.")

        exp_dt = datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc)
        UserRepository.revoke_token(db, jti=jti, token_type="refresh", user_id=user.id, expires_at=exp_dt)

        access_tok, _, _ = create_access_token(user.public_id, user.role.name, settings)
        new_refresh_tok, _, _ = create_refresh_token(user.public_id, user.role.name, settings)
        return {
            "access_token": access_tok,
            "refresh_token": new_refresh_tok,
            "token_type": "bearer",
            "expires_in_seconds": settings.access_token_expire_minutes * 60,
        }

    @staticmethod
    def logout(
        db: Session,
        *,
        access_token: Optional[str],
        refresh_token: Optional[str],
        user: User,
        settings: Settings,
    ) -> None:
        for tok, expected in ((access_token, "access"), (refresh_token, "refresh")):
            if not tok or tok.startswith(settings.api_key_prefix):
                continue
            try:
                payload = decode_token(tok, settings, expected_type=expected)
                exp_dt = datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc)
                UserRepository.revoke_token(
                    db,
                    jti=str(payload["jti"]),
                    token_type=expected,
                    user_id=user.id,
                    expires_at=exp_dt,
                )
            except AuthenticationError:
                continue

    @staticmethod
    def issue_email_verification(db: Session, *, user: User) -> str:
        raw_tok, hash_tok = generate_action_token()
        user.verification_token_hash = hash_tok
        user.verification_expires_at = _utcnow() + timedelta(hours=24)
        db.flush()
        return raw_tok

    @staticmethod
    def confirm_email_verification(db: Session, *, raw_token: str) -> User:
        digest = hash_action_token(raw_token)
        user = UserRepository.get_by_verification_token_hash(db, digest)
        expires = _ensure_utc(user.verification_expires_at) if user else None
        if user is None or expires is None or expires < _utcnow():
            raise ValidationPlatformError("Invalid or expired verification token.")
        user.is_verified = True
        if user.status == "pending_verification":
            user.status = "active"
        user.verification_token_hash = None
        user.verification_expires_at = None
        db.flush()
        return user

    @staticmethod
    def request_password_reset(db: Session, *, email: str) -> Optional[str]:
        user = UserRepository.get_by_email(db, email)
        if user is None:
            return None
        raw_tok, hash_tok = generate_action_token()
        user.reset_token_hash = hash_tok
        user.reset_expires_at = _utcnow() + timedelta(minutes=30)
        db.flush()
        return raw_tok

    @staticmethod
    def confirm_password_reset(db: Session, *, raw_token: str, new_password: str) -> None:
        digest = hash_action_token(raw_token)
        user = UserRepository.get_by_reset_token_hash(db, digest)
        expires = _ensure_utc(user.reset_expires_at) if user else None
        if user is None or expires is None or expires < _utcnow():
            raise ValidationPlatformError("Invalid or expired password reset token.")
        user.password_hash = hash_password(new_password)
        user.reset_token_hash = None
        user.reset_expires_at = None
        db.flush()
