"""Repository helpers for users, API keys, models, subscriptions, usage, jobs, and audit logs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from backend.app.models.entities import (
    APIKey,
    AuditLog,
    BillingRecord,
    ModelRegistryEntry,
    OptimizationJob,
    PredictionRequest,
    ResearchExperiment,
    RevokedToken,
    Role,
    Subscription,
    SubscriptionPlan,
    UsageRecord,
    User,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def month_window_start(now: Optional[datetime] = None) -> datetime:
    ref = now or utcnow()
    return ref.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


class UserRepository:
    @staticmethod
    def get_role_by_name(db: Session, name: str) -> Optional[Role]:
        return db.scalar(select(Role).where(Role.name == name))

    @staticmethod
    def get_by_email(db: Session, email: str) -> Optional[User]:
        return db.scalar(
            select(User)
            .options(joinedload(User.role))
            .where(func.lower(User.email) == email.strip().lower())
        )

    @staticmethod
    def get_by_public_id(db: Session, public_id: str) -> Optional[User]:
        return db.scalar(
            select(User)
            .options(joinedload(User.role))
            .where(User.public_id == public_id)
        )

    @staticmethod
    def get_by_verification_token_hash(db: Session, token_hash: str) -> Optional[User]:
        return db.scalar(
            select(User)
            .options(joinedload(User.role))
            .where(User.verification_token_hash == token_hash)
        )

    @staticmethod
    def get_by_reset_token_hash(db: Session, token_hash: str) -> Optional[User]:
        return db.scalar(
            select(User)
            .options(joinedload(User.role))
            .where(User.reset_token_hash == token_hash)
        )

    @staticmethod
    def is_token_revoked(db: Session, jti: str) -> bool:
        return db.scalar(select(RevokedToken.id).where(RevokedToken.jti == jti)) is not None

    @staticmethod
    def revoke_token(db: Session, *, jti: str, token_type: str, user_id: int, expires_at: datetime) -> None:
        if not UserRepository.is_token_revoked(db, jti):
            db.add(RevokedToken(jti=jti, token_type=token_type, user_id=user_id, expires_at=expires_at))
            db.flush()

    @staticmethod
    def list_users(db: Session, limit: int = 100, offset: int = 0) -> List[User]:
        return list(
            db.scalars(select(User).options(joinedload(User.role)).order_by(User.id.asc()).limit(limit).offset(offset))
        )


class SubscriptionRepository:
    @staticmethod
    def get_plan_by_code(db: Session, code: str) -> Optional[SubscriptionPlan]:
        return db.scalar(select(SubscriptionPlan).where(SubscriptionPlan.code == code.upper()))

    @staticmethod
    def list_plans(db: Session) -> List[SubscriptionPlan]:
        return list(db.scalars(select(SubscriptionPlan).order_by(SubscriptionPlan.id.asc())))

    @staticmethod
    def get_active_subscription(db: Session, user_id: int) -> Optional[Subscription]:
        return db.scalar(
            select(Subscription)
            .options(joinedload(Subscription.plan))
            .where(Subscription.user_id == user_id, Subscription.status.in_(["active", "trialing"]))
            .order_by(Subscription.id.desc())
        )

    @staticmethod
    def assign_plan(
        db: Session,
        *,
        user_id: int,
        plan: SubscriptionPlan,
        provider_name: Optional[str] = None,
        provider_subscription_id: Optional[str] = None,
    ) -> Subscription:
        existing = SubscriptionRepository.get_active_subscription(db, user_id)
        now = utcnow()
        if existing is not None:
            existing.plan_id = plan.id
            existing.provider_name = provider_name or existing.provider_name
            existing.provider_subscription_id = provider_subscription_id or existing.provider_subscription_id
            existing.current_period_start = now
            existing.current_period_end = now + timedelta(days=30)
            db.flush()
            return existing
        sub = Subscription(
            user_id=user_id,
            plan_id=plan.id,
            status="active",
            current_period_start=now,
            current_period_end=now + timedelta(days=30),
            provider_name=provider_name,
            provider_subscription_id=provider_subscription_id,
        )
        db.add(sub)
        db.flush()
        return sub


class APIKeyRepository:
    @staticmethod
    def list_for_user(db: Session, user_id: int) -> List[APIKey]:
        return list(
            db.scalars(
                select(APIKey)
                .options(joinedload(APIKey.plan))
                .where(APIKey.user_id == user_id)
                .order_by(APIKey.created_at.desc())
            )
        )

    @staticmethod
    def get_by_public_id(db: Session, public_id: str) -> Optional[APIKey]:
        return db.scalar(
            select(APIKey)
            .options(joinedload(APIKey.user).joinedload(User.role), joinedload(APIKey.plan))
            .where(APIKey.public_id == public_id)
        )

    @staticmethod
    def get_by_prefix(db: Session, key_prefix: str) -> Optional[APIKey]:
        return db.scalar(
            select(APIKey)
            .options(joinedload(APIKey.user).joinedload(User.role), joinedload(APIKey.plan))
            .where(APIKey.key_prefix == key_prefix)
        )


class ModelRepository:
    @staticmethod
    def list_all(db: Session, include_unavailable: bool = True) -> List[ModelRegistryEntry]:
        stmt = select(ModelRegistryEntry).order_by(ModelRegistryEntry.is_default.desc(), ModelRegistryEntry.id.asc())
        if not include_unavailable:
            stmt = stmt.where(ModelRegistryEntry.availability_status == "available", ModelRegistryEntry.is_verified.is_(True))
        return list(db.scalars(stmt))

    @staticmethod
    def get_by_model_id(db: Session, model_id: str) -> Optional[ModelRegistryEntry]:
        return db.scalar(select(ModelRegistryEntry).where(ModelRegistryEntry.model_id == model_id))

    @staticmethod
    def get_default_available(db: Session) -> Optional[ModelRegistryEntry]:
        return db.scalar(
            select(ModelRegistryEntry)
            .where(
                ModelRegistryEntry.is_default.is_(True),
                ModelRegistryEntry.availability_status == "available",
                ModelRegistryEntry.is_verified.is_(True),
            )
        ) or db.scalar(
            select(ModelRegistryEntry)
            .where(
                ModelRegistryEntry.availability_status == "available",
                ModelRegistryEntry.is_verified.is_(True),
            )
            .order_by(ModelRegistryEntry.id.asc())
        )


class UsageAndAuditRepository:
    @staticmethod
    def count_monthly_usage(db: Session, user_id: int) -> int:
        start = month_window_start()
        total = db.scalar(
            select(func.coalesce(func.sum(UsageRecord.usage_units), 0)).where(
                UsageRecord.user_id == user_id,
                UsageRecord.created_at >= start,
            )
        )
        return int(total or 0)

    @staticmethod
    def count_monthly_optimization_jobs(db: Session, user_id: int) -> int:
        start = month_window_start()
        total = db.scalar(
            select(func.count(OptimizationJob.id)).where(
                OptimizationJob.user_id == user_id,
                OptimizationJob.created_at >= start,
            )
        )
        return int(total or 0)

    @staticmethod
    def record_usage(db: Session, **kwargs: Any) -> UsageRecord:
        entry = UsageRecord(**kwargs)
        db.add(entry)
        db.flush()
        return entry

    @staticmethod
    def record_prediction(db: Session, **kwargs: Any) -> PredictionRequest:
        entry = PredictionRequest(**kwargs)
        db.add(entry)
        db.flush()
        return entry

    @staticmethod
    def add_audit_log(
        db: Session,
        *,
        actor_user_id: Optional[int],
        action: str,
        resource_type: str,
        resource_id: str,
        status: str = "success",
        details: Optional[Dict[str, Any]] = None,
        ip_address: Optional[str] = None,
    ) -> AuditLog:
        entry = AuditLog(
            actor_user_id=actor_user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            status=status,
            details_json=details or {},
            ip_address=ip_address,
        )
        db.add(entry)
        db.flush()
        return entry

    @staticmethod
    def list_audit_logs(db: Session, limit: int = 100) -> List[AuditLog]:
        return list(db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)))


class ResearchAndOptimizationRepository:
    @staticmethod
    def create_experiment(db: Session, **kwargs: Any) -> ResearchExperiment:
        exp = ResearchExperiment(experiment_id=kwargs.pop("experiment_id", str(uuid.uuid4())), **kwargs)
        db.add(exp)
        db.flush()
        return exp

    @staticmethod
    def get_experiment(db: Session, experiment_id: str) -> Optional[ResearchExperiment]:
        return db.scalar(select(ResearchExperiment).where(ResearchExperiment.experiment_id == experiment_id))

    @staticmethod
    def list_experiments(db: Session, user_id: Optional[int] = None, limit: int = 100) -> List[ResearchExperiment]:
        stmt = select(ResearchExperiment).order_by(ResearchExperiment.created_at.desc()).limit(limit)
        if user_id is not None:
            stmt = stmt.where(ResearchExperiment.user_id == user_id)
        return list(db.scalars(stmt))

    @staticmethod
    def create_optimization_job(db: Session, **kwargs: Any) -> OptimizationJob:
        job = OptimizationJob(job_id=kwargs.pop("job_id", str(uuid.uuid4())), **kwargs)
        db.add(job)
        db.flush()
        return job

    @staticmethod
    def get_optimization_job(db: Session, job_id: str) -> Optional[OptimizationJob]:
        return db.scalar(select(OptimizationJob).where(OptimizationJob.job_id == job_id))

    @staticmethod
    def list_optimization_jobs(db: Session, user_id: Optional[int] = None, limit: int = 100) -> List[OptimizationJob]:
        stmt = select(OptimizationJob).order_by(OptimizationJob.created_at.desc()).limit(limit)
        if user_id is not None:
            stmt = stmt.where(OptimizationJob.user_id == user_id)
        return list(db.scalars(stmt))


class BillingRepository:
    @staticmethod
    def create_billing_record(db: Session, **kwargs: Any) -> BillingRecord:
        rec = BillingRecord(**kwargs)
        db.add(rec)
        db.flush()
        return rec

    @staticmethod
    def get_by_event_id(db: Session, provider_event_id: str) -> Optional[BillingRecord]:
        return db.scalar(select(BillingRecord).where(BillingRecord.provider_event_id == provider_event_id))

    @staticmethod
    def get_by_invoice_id(db: Session, invoice_id: str) -> Optional[BillingRecord]:
        return db.scalar(select(BillingRecord).where(BillingRecord.invoice_id == invoice_id))

    @staticmethod
    def list_for_user(db: Session, user_id: int) -> List[BillingRecord]:
        return list(
            db.scalars(
                select(BillingRecord).where(BillingRecord.user_id == user_id).order_by(BillingRecord.created_at.desc())
            )
        )
