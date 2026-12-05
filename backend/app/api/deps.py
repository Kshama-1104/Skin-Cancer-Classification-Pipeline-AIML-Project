"""FastAPI dependencies for DB sessions, JWT/API-key auth, RBAC, quotas, and usage telemetry."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Generator, Optional

from fastapi import Depends, Header, Request
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthenticationError, AuthorizationError
from backend.app.core.security import decode_token
from backend.app.database.base import session_scope
from backend.app.models.entities import APIKey, SubscriptionPlan, User
from backend.app.repositories.platform_repos import UsageAndAuditRepository, UserRepository
from backend.app.services.api_key_service import APIKeyService
from backend.app.services.usage.service import (
    RateLimiterService,
    enforce_monthly_quota,
    resolve_effective_plan,
)


@dataclass
class AuthPrincipal:
    """Authenticated caller resolved from either a JWT Bearer access token or an API key."""

    user: User
    api_key: Optional[APIKey]
    plan: SubscriptionPlan
    auth_method: str
    raw_token: str

    @property
    def role_name(self) -> str:
        return self.user.role.name


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Generator[Session, None, None]:
    yield from session_scope(request.app.state.session_factory)


def _extract_credential(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        raise AuthenticationError("Authorization header must use Bearer scheme.")
    if x_api_key:
        return x_api_key.strip()
    raise AuthenticationError("Authentication credentials were not provided.")


def get_current_principal(
    request: Request,
    credential: str = Depends(_extract_credential),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> AuthPrincipal:
    prefix = settings.api_key_prefix
    if credential.startswith(prefix) or credential.startswith("skc_"):
        key_rec = APIKeyService.authenticate(db, presented_key=credential, settings=settings)
        plan = resolve_effective_plan(db, user_id=key_rec.user_id, api_key=key_rec)
        return AuthPrincipal(
            user=key_rec.user,
            api_key=key_rec,
            plan=plan,
            auth_method="api_key",
            raw_token=credential,
        )

    payload = decode_token(credential, settings, expected_type="access")
    jti = str(payload["jti"])
    if UserRepository.is_token_revoked(db, jti):
        raise AuthenticationError("Access token has been revoked.")

    user = UserRepository.get_by_public_id(db, str(payload["sub"]))
    if user is None:
        raise AuthenticationError("Authenticated user no longer exists.")
    if not user.is_active or user.status == "suspended":
        raise AuthorizationError("User account is inactive or suspended.")

    plan = resolve_effective_plan(db, user_id=user.id, api_key=None)
    return AuthPrincipal(
        user=user,
        api_key=None,
        plan=plan,
        auth_method="jwt",
        raw_token=credential,
    )


def enforce_api_usage_and_limits(
    request: Request,
    principal: AuthPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db),
) -> Generator[AuthPrincipal, None, None]:
    """Enforce monthly quotas, minute rate limits, concurrency limits, and persist UsageRecord."""
    rate_limiter: RateLimiterService = request.app.state.rate_limiter
    endpoint = request.url.path
    api_key_id = principal.api_key.id if principal.api_key is not None else None
    conc_key = f"k:{api_key_id}" if api_key_id is not None else f"u:{principal.user.id}"

    enforce_monthly_quota(db, user_id=principal.user.id, plan=principal.plan, units=1)
    rl_res = rate_limiter.check_rate_limit(
        user_id=principal.user.id,
        api_key_id=api_key_id,
        endpoint=endpoint,
        plan=principal.plan,
    )
    request.state.rate_limit = rl_res
    rate_limiter.acquire_concurrency(conc_key, principal.plan.concurrent_limit)

    t0 = time.perf_counter()
    http_status = 200
    had_exception = False
    try:
        yield principal
    except Exception as exc:
        had_exception = True
        http_status = getattr(exc, "status_code", 500)
        raise
    finally:
        rate_limiter.release_concurrency(conc_key)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        request_id = getattr(request.state, "request_id", "unknown")
        try:
            if had_exception:
                db.rollback()
            UsageAndAuditRepository.record_usage(
                db,
                request_id=request_id,
                user_id=principal.user.id,
                api_key_id=api_key_id,
                subscription_plan_code=principal.plan.code,
                endpoint=endpoint,
                method=request.method,
                http_status=http_status,
                processing_time_ms=round(elapsed_ms, 3),
                usage_units=1,
            )
            if had_exception:
                db.commit()
        except Exception:
            # Never mask an API response if telemetry recording fails
            pass


def require_roles(*allowed_roles: str) -> Callable[..., AuthPrincipal]:
    def _dep(principal: AuthPrincipal = Depends(enforce_api_usage_and_limits)) -> AuthPrincipal:
        if principal.role_name not in allowed_roles:
            raise AuthorizationError(
                f"Access denied. Required roles: {', '.join(allowed_roles)}."
            )
        return principal

    return _dep


def require_research_access(principal: AuthPrincipal = Depends(enforce_api_usage_and_limits)) -> AuthPrincipal:
    if principal.role_name in ("researcher", "admin") or principal.plan.allow_research_endpoints:
        return principal
    raise AuthorizationError(
        "Research endpoints require the 'researcher'/'admin' role or a Research/Enterprise plan."
    )


def require_optimization_access(principal: AuthPrincipal = Depends(enforce_api_usage_and_limits)) -> AuthPrincipal:
    if principal.role_name in ("researcher", "admin") or principal.plan.allow_optimization_endpoints:
        return principal
    raise AuthorizationError(
        "Optimization endpoints require Developer/Research/Enterprise plan or researcher/admin role."
    )
