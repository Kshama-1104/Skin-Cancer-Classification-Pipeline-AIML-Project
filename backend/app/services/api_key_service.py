"""Cryptographic API key lifecycle (create, list, revoke, rotate, verify)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthenticationError, AuthorizationError, ConflictError, NotFoundError
from backend.app.core.security import generate_api_key, verify_api_key_hash
from backend.app.models.entities import APIKey, User
from backend.app.repositories.platform_repos import APIKeyRepository, SubscriptionRepository


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class APIKeyService:
    """Manages developer and researcher API keys using hashed secrets and immediate revocation."""

    @staticmethod
    def create_key(
        db: Session,
        *,
        user: User,
        name: str,
        expires_in_days: Optional[int],
        settings: Settings,
    ) -> Tuple[APIKey, str]:
        clean_name = name.strip()
        existing = db.scalar(select(APIKey).where(APIKey.user_id == user.id, APIKey.name == clean_name))
        if existing is not None:
            raise ConflictError(f"API key named '{clean_name}' already exists for this user.")

        sub = SubscriptionRepository.get_active_subscription(db, user.id)
        plan_id = sub.plan_id if sub is not None else None
        generated = generate_api_key(settings)
        expires_at = (_utcnow() + timedelta(days=expires_in_days)) if expires_in_days else None

        api_key = APIKey(
            public_id=str(uuid.uuid4()),
            user_id=user.id,
            plan_id=plan_id,
            name=clean_name,
            key_prefix=generated.key_prefix,
            key_hash=generated.key_hash,
            is_active=True,
            expires_at=expires_at,
        )
        db.add(api_key)
        db.flush()
        db.refresh(api_key)
        return api_key, generated.plaintext_key

    @staticmethod
    def list_keys(db: Session, *, user: User) -> List[APIKey]:
        return APIKeyRepository.list_for_user(db, user.id)

    @staticmethod
    def revoke_key(db: Session, *, key_public_id: str, actor: User, is_admin: bool = False) -> APIKey:
        key = APIKeyRepository.get_by_public_id(db, key_public_id)
        if key is None:
            raise NotFoundError("API key not found.")
        if key.user_id != actor.id and not is_admin:
            raise AuthorizationError("You do not have permission to revoke this API key.")
        key.is_active = False
        key.revoked_at = _utcnow()
        db.flush()
        return key

    @staticmethod
    def rotate_key(
        db: Session,
        *,
        key_public_id: str,
        actor: User,
        settings: Settings,
        expires_in_days: Optional[int] = None,
    ) -> Tuple[APIKey, str]:
        old_key = APIKeyRepository.get_by_public_id(db, key_public_id)
        if old_key is None:
            raise NotFoundError("API key not found.")
        if old_key.user_id != actor.id:
            raise AuthorizationError("You do not have permission to rotate this API key.")

        old_key.is_active = False
        old_key.revoked_at = _utcnow()
        # Free the original name cleanly by renaming revoked record suffix so the rotated key keeps the clean name
        original_name = old_key.name
        old_key.name = f"{original_name} (revoked {old_key.public_id[:8]})"
        db.flush()

        generated = generate_api_key(settings)
        new_expiry = (
            (_utcnow() + timedelta(days=expires_in_days))
            if expires_in_days is not None
            else old_key.expires_at
        )
        rotated = APIKey(
            public_id=str(uuid.uuid4()),
            user_id=old_key.user_id,
            plan_id=old_key.plan_id,
            name=original_name,
            key_prefix=generated.key_prefix,
            key_hash=generated.key_hash,
            is_active=True,
            expires_at=new_expiry,
        )
        db.add(rotated)
        db.flush()
        db.refresh(rotated)
        return rotated, generated.plaintext_key

    @staticmethod
    def authenticate(db: Session, *, presented_key: str, settings: Settings) -> APIKey:
        if "." not in presented_key:
            raise AuthenticationError("Malformed API key format.")
        key_prefix = presented_key.split(".", 1)[0]
        record = APIKeyRepository.get_by_prefix(db, key_prefix)
        if record is None:
            raise AuthenticationError("Invalid API key.")
        if not verify_api_key_hash(presented_key, record.key_hash, settings.api_key_pepper):
            raise AuthenticationError("Invalid API key.")
        if not record.is_active or record.revoked_at is not None:
            raise AuthenticationError("API key has been revoked.")
        exp = _ensure_utc(record.expires_at)
        if exp is not None and exp < _utcnow():
            raise AuthenticationError("API key has expired.")
        if not record.user.is_active or record.user.status == "suspended":
            raise AuthorizationError("Associated account is suspended or inactive.")

        record.last_used_at = _utcnow()
        record.usage_count += 1
        db.flush()
        return record
