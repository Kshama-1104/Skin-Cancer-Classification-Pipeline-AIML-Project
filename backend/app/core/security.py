"""Argon2id password hashing, JWT access/refresh tokens, and HMAC-SHA256 API key security."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
from typing import Any, Dict, Optional, Tuple
import uuid

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
import jwt

from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthenticationError


_PASSWORD_HASHER = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2)


def hash_password(plain_password: str) -> str:
    """Hash a password using Argon2id."""
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a password against an Argon2id hash in constant time."""
    try:
        return _PASSWORD_HASHER.verify(password_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def create_token(
    *,
    subject: str,
    role: str,
    token_type: str,
    settings: Settings,
    expires_delta: timedelta,
) -> Tuple[str, str, datetime]:
    """Create a signed JWT (`access` or `refresh`) and return `(encoded, jti, expires_at)`."""
    now = datetime.now(timezone.utc)
    expires_at = now + expires_delta
    jti = str(uuid.uuid4())
    payload: Dict[str, Any] = {
        "sub": subject,
        "role": role,
        "type": token_type,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    encoded = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return encoded, jti, expires_at


def create_access_token(user_id: str, role: str, settings: Settings) -> Tuple[str, str, datetime]:
    return create_token(
        subject=user_id,
        role=role,
        token_type="access",
        settings=settings,
        expires_delta=timedelta(minutes=settings.access_token_expire_minutes),
    )


def create_refresh_token(user_id: str, role: str, settings: Settings) -> Tuple[str, str, datetime]:
    return create_token(
        subject=user_id,
        role=role,
        token_type="refresh",
        settings=settings,
        expires_delta=timedelta(days=settings.refresh_token_expire_days),
    )


def decode_token(token: str, settings: Settings, expected_type: Optional[str] = None) -> Dict[str, Any]:
    """Decode and validate a JWT signature, expiry, and optional token type."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "jti", "exp", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token") from exc

    if expected_type and payload.get("type") != expected_type:
        raise AuthenticationError(f"Expected '{expected_type}' token")
    return payload


@dataclass(frozen=True)
class GeneratedAPIKey:
    """One-time plain API key returned at creation/rotation alongside hashed DB attributes."""

    plaintext_key: str
    key_prefix: str
    key_hash: str


def generate_api_key(settings: Settings) -> GeneratedAPIKey:
    """Generate a cryptographically random API key with identifiable non-secret prefix."""
    public_id = secrets.token_hex(4)  # 8 hex chars shown in dashboard/listing
    secret_part = secrets.token_urlsafe(32)
    base_prefix = settings.api_key_prefix
    if not base_prefix.endswith("_"):
        base_prefix = f"{base_prefix}_"
    key_prefix = f"{base_prefix}{public_id}"
    plaintext = f"{key_prefix}.{secret_part}"
    digest = hash_api_key(plaintext, settings.api_key_pepper)
    return GeneratedAPIKey(plaintext_key=plaintext, key_prefix=key_prefix, key_hash=digest)


def hash_api_key(plaintext_key: str, pepper: str) -> str:
    """Compute keyed HMAC-SHA256 digest of an API key so raw keys are never stored."""
    return hmac.new(
        pepper.encode("utf-8"),
        plaintext_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_api_key_hash(plaintext_key: str, stored_hash: str, pepper: str) -> bool:
    """Verify presented API key against stored HMAC-SHA256 digest in constant time."""
    candidate = hash_api_key(plaintext_key, pepper)
    return hmac.compare_digest(candidate, stored_hash)


def hash_action_token(raw_token: str) -> str:
    """Hash one-time email verification or password reset tokens before DB storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_action_token() -> Tuple[str, str]:
    """Generate `(raw_token, sha256_digest)` for email verification or password reset."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_action_token(raw)
