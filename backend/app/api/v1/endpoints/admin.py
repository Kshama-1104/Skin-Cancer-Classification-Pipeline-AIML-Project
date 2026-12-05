"""Administrator-only endpoints for user, key, model, plan, job, analytics, and audit management."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, get_db, get_settings_dep, require_roles
from backend.app.api.v1.endpoints.api_keys import _to_summary
from backend.app.api.v1.endpoints.models import to_model_response
from backend.app.core.config import Settings
from backend.app.repositories.platform_repos import (
    ResearchAndOptimizationRepository,
    UsageAndAuditRepository,
    UserRepository,
)
from backend.app.schemas.api_keys import APIKeySummaryResponse
from backend.app.schemas.auth import UserProfileResponse
from backend.app.schemas.models import ModelRegistryResponse
from backend.app.schemas.optimization import OptimizationJobStatusResponse
from backend.app.schemas.platform import (
    AdminModelRegisterRequest,
    AdminModelUpdateRequest,
    AdminPlanUpdateRequest,
    AdminUserUpdateRequest,
    SubscriptionPlanResponse,
)
from backend.app.services.admin_service import AdminPlatformService
from backend.app.services.api_key_service import APIKeyService
from backend.app.services.usage.service import resolve_effective_plan


router = APIRouter(prefix="/admin", tags=["Administration"])


@router.get("/users", response_model=List[UserProfileResponse])
def admin_list_users(
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> List[UserProfileResponse]:
    del principal
    rows = UserRepository.list_users(db)
    return [
        UserProfileResponse(
            id=u.public_id,
            email=u.email,
            full_name=u.full_name,
            role=u.role.name,
            status=u.status,
            is_active=u.is_active,
            is_verified=u.is_verified,
            subscription_plan=resolve_effective_plan(db, user_id=u.id, api_key=None).code,
            created_at=u.created_at,
        )
        for u in rows
    ]


@router.patch("/users/{user_id}", response_model=UserProfileResponse)
def admin_update_user(
    user_id: str,
    payload: AdminUserUpdateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> UserProfileResponse:
    updated = AdminPlatformService.update_user(
        db,
        actor=principal.user,
        target_user_public_id=user_id,
        role_name=payload.role,
        status=payload.status,
        is_active=payload.is_active,
        plan_code=payload.plan_code,
        ip_address=request.client.host if request.client else None,
    )
    plan = resolve_effective_plan(db, user_id=updated.id, api_key=None)
    return UserProfileResponse(
        id=updated.public_id,
        email=updated.email,
        full_name=updated.full_name,
        role=updated.role.name,
        status=updated.status,
        is_active=updated.is_active,
        is_verified=updated.is_verified,
        subscription_plan=plan.code,
        created_at=updated.created_at,
    )


@router.post("/api-keys/{key_id}/revoke", response_model=APIKeySummaryResponse)
def admin_revoke_api_key(
    key_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> APIKeySummaryResponse:
    revoked = APIKeyService.revoke_key(db, key_public_id=key_id, actor=principal.user, is_admin=True)
    UsageAndAuditRepository.add_audit_log(
        db,
        actor_user_id=principal.user.id,
        action="admin.api_key_revoked",
        resource_type="api_key",
        resource_id=key_id,
        ip_address=request.client.host if request.client else None,
    )
    return _to_summary(revoked)


@router.post("/models", response_model=ModelRegistryResponse, status_code=201)
def admin_register_model(
    payload: AdminModelRegisterRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> ModelRegistryResponse:
    """Register and automatically verify a model checkpoint before marking it available."""
    entry = AdminPlatformService.register_model(
        db,
        actor=principal.user,
        settings=settings,
        ip_address=request.client.host if request.client else None,
        **payload.model_dump(),
    )
    return to_model_response(entry)


@router.patch("/models/{model_id}", response_model=ModelRegistryResponse)
def admin_update_model(
    model_id: str,
    payload: AdminModelUpdateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> ModelRegistryResponse:
    entry = AdminPlatformService.update_model(
        db,
        actor=principal.user,
        model_id=model_id,
        availability_status=payload.availability_status,
        unavailable_reason=payload.unavailable_reason,
        is_default=payload.is_default,
        ip_address=request.client.host if request.client else None,
    )
    return to_model_response(entry)


@router.patch("/plans/{plan_code}", response_model=SubscriptionPlanResponse)
def admin_update_plan(
    plan_code: str,
    payload: AdminPlanUpdateRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> SubscriptionPlanResponse:
    plan = AdminPlatformService.update_plan(
        db,
        actor=principal.user,
        plan_code=plan_code,
        updates=payload.model_dump(),
        ip_address=request.client.host if request.client else None,
    )
    return SubscriptionPlanResponse(
        code=plan.code,
        name=plan.name,
        monthly_request_limit=plan.monthly_request_limit,
        rate_limit_per_minute=plan.rate_limit_per_minute,
        concurrent_limit=plan.concurrent_limit,
        max_optimization_jobs_per_month=plan.max_optimization_jobs_per_month,
        allow_research_endpoints=plan.allow_research_endpoints,
        allow_optimization_endpoints=plan.allow_optimization_endpoints,
        price_cents_monthly=plan.price_cents_monthly,
        currency=plan.currency,
        features=dict(plan.features_json),
        is_active=plan.is_active,
    )


@router.get("/analytics", response_model=Dict[str, Any])
def admin_analytics(
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    del principal
    return AdminPlatformService.get_analytics(db)


@router.get("/jobs", response_model=List[OptimizationJobStatusResponse])
def admin_list_jobs(
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> List[OptimizationJobStatusResponse]:
    del principal
    jobs = ResearchAndOptimizationRepository.list_optimization_jobs(db, user_id=None, limit=100)
    return [
        OptimizationJobStatusResponse(
            job_id=j.job_id,
            algorithm=j.algorithm,
            status=j.status,
            cancel_requested=j.cancel_requested,
            config=dict(j.config_json or {}),
            eval_count=j.eval_count,
            execution_time_seconds=j.execution_time_seconds,
            error_message=j.error_message,
            created_at=j.created_at,
            started_at=j.started_at,
            completed_at=j.completed_at,
        )
        for j in jobs
    ]


@router.get("/usage", response_model=List[Dict[str, Any]])
def admin_inspect_usage(
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    del principal
    return [
        {
            "request_id": u.request_id,
            "user_id": u.user_id,
            "api_key_id": u.api_key_id,
            "plan": u.subscription_plan_code,
            "endpoint": u.endpoint,
            "method": u.method,
            "http_status": u.http_status,
            "processing_time_ms": u.processing_time_ms,
            "usage_units": u.usage_units,
            "created_at": u.created_at.isoformat(),
        }
        for u in AdminPlatformService.list_usage_records(db)
    ]


@router.get("/audit-logs", response_model=List[Dict[str, Any]])
def admin_audit_logs(
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    del principal
    return [
        {
            "id": a.id,
            "actor_user_id": a.actor_user_id,
            "action": a.action,
            "resource_type": a.resource_type,
            "resource_id": a.resource_id,
            "status": a.status,
            "details": a.details_json,
            "ip_address": a.ip_address,
            "created_at": a.created_at.isoformat(),
        }
        for a in AdminPlatformService.list_audit_logs(db)
    ]


@router.get("/health", response_model=Dict[str, Any])
def admin_system_health(
    request: Request,
    principal: AuthPrincipal = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> Dict[str, Any]:
    del principal
    analytics = AdminPlatformService.get_analytics(db)
    return {
        "status": "ok",
        "environment": settings.app_env,
        "database_backend": settings.database_url.split("://", 1)[0],
        "redis_connected": request.app.state.rate_limiter._redis_client is not None,
        "celery_enabled": settings.optimization_use_celery,
        "analytics": analytics,
    }
