"""Administrative management service with mandatory immutable audit logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ConflictError, NotFoundError, ValidationPlatformError
from backend.app.models.entities import (
    APIKey,
    AuditLog,
    ModelRegistryEntry,
    OptimizationJob,
    PredictionRequest,
    SubscriptionPlan,
    UsageRecord,
    User,
)
from backend.app.repositories.platform_repos import (
    ModelRepository,
    SubscriptionRepository,
    UsageAndAuditRepository,
    UserRepository,
)
from skin_cancer_pipeline.inference.loader import load_verified_model
from skin_cancer_pipeline.inference.preprocess import PreprocessConfig
from skin_cancer_pipeline.inference.registry import ModelSpec


class AdminPlatformService:
    """Privileged platform administration controls writing audit trails on every mutation."""

    @staticmethod
    def update_user(
        db: Session,
        *,
        actor: User,
        target_user_public_id: str,
        role_name: Optional[str] = None,
        status: Optional[str] = None,
        is_active: Optional[bool] = None,
        plan_code: Optional[str] = None,
        ip_address: Optional[str] = None,
    ) -> User:
        target = UserRepository.get_by_public_id(db, target_user_public_id)
        if target is None:
            raise NotFoundError("Target user not found.")

        changes: Dict[str, Any] = {}
        if role_name is not None:
            role = UserRepository.get_role_by_name(db, role_name)
            if role is None:
                raise ValidationPlatformError(f"Unknown role '{role_name}'.")
            target.role_id = role.id
            changes["role"] = role_name
        if status is not None:
            target.status = status
            changes["status"] = status
        if is_active is not None:
            target.is_active = is_active
            changes["is_active"] = is_active
        if plan_code is not None:
            plan = SubscriptionRepository.get_plan_by_code(db, plan_code)
            if plan is None:
                raise NotFoundError(f"Unknown plan '{plan_code}'.")
            SubscriptionRepository.assign_plan(db, user_id=target.id, plan=plan)
            changes["plan_code"] = plan_code

        UsageAndAuditRepository.add_audit_log(
            db,
            actor_user_id=actor.id,
            action="admin.user_updated",
            resource_type="user",
            resource_id=target.public_id,
            details=changes,
            ip_address=ip_address,
        )
        db.flush()
        db.refresh(target)
        return target

    @staticmethod
    def update_model(
        db: Session,
        *,
        actor: User,
        model_id: str,
        availability_status: Optional[str] = None,
        unavailable_reason: Optional[str] = None,
        is_default: Optional[bool] = None,
        ip_address: Optional[str] = None,
    ) -> ModelRegistryEntry:
        entry = ModelRepository.get_by_model_id(db, model_id)
        if entry is None:
            raise NotFoundError(f"Model '{model_id}' not found.")

        changes: Dict[str, Any] = {}
        if availability_status is not None:
            if availability_status == "available" and not entry.is_verified:
                raise ValidationPlatformError(
                    "Cannot mark an unverified checkpoint as available without passing verification."
                )
            entry.availability_status = availability_status
            changes["availability_status"] = availability_status
        if unavailable_reason is not None:
            entry.unavailable_reason = unavailable_reason
            changes["unavailable_reason"] = unavailable_reason
        if is_default is not None:
            if is_default and entry.availability_status != "available":
                raise ValidationPlatformError("Default model must have availability_status='available'.")
            if is_default:
                for other in ModelRepository.list_all(db, include_unavailable=True):
                    other.is_default = False
            entry.is_default = is_default
            changes["is_default"] = is_default

        UsageAndAuditRepository.add_audit_log(
            db,
            actor_user_id=actor.id,
            action="admin.model_updated",
            resource_type="model",
            resource_id=model_id,
            details=changes,
            ip_address=ip_address,
        )
        db.flush()
        db.refresh(entry)
        return entry

    @staticmethod
    def update_plan(
        db: Session,
        *,
        actor: User,
        plan_code: str,
        updates: Dict[str, Any],
        ip_address: Optional[str] = None,
    ) -> SubscriptionPlan:
        plan = SubscriptionRepository.get_plan_by_code(db, plan_code)
        if plan is None:
            raise NotFoundError(f"Plan '{plan_code}' not found.")
        applied: Dict[str, Any] = {}
        for k, v in updates.items():
            if v is not None and hasattr(plan, k):
                setattr(plan, k, v)
                applied[k] = v
        UsageAndAuditRepository.add_audit_log(
            db,
            actor_user_id=actor.id,
            action="admin.plan_updated",
            resource_type="subscription_plan",
            resource_id=plan.code,
            details=applied,
            ip_address=ip_address,
        )
        db.flush()
        db.refresh(plan)
        return plan

    @staticmethod
    def get_analytics(db: Session) -> Dict[str, Any]:
        return {
            "total_users": int(db.scalar(select(func.count(User.id))) or 0),
            "active_api_keys": int(db.scalar(select(func.count(APIKey.id)).where(APIKey.is_active.is_(True))) or 0),
            "total_predictions": int(db.scalar(select(func.count(PredictionRequest.id))) or 0),
            "total_usage_events": int(db.scalar(select(func.count(UsageRecord.id))) or 0),
            "optimization_jobs": {
                "total": int(db.scalar(select(func.count(OptimizationJob.id))) or 0),
                "completed": int(
                    db.scalar(select(func.count(OptimizationJob.id)).where(OptimizationJob.status == "completed")) or 0
                ),
                "running": int(
                    db.scalar(select(func.count(OptimizationJob.id)).where(OptimizationJob.status == "running")) or 0
                ),
            },
            "verified_available_models": int(
                db.scalar(
                    select(func.count(ModelRegistryEntry.id)).where(
                        ModelRegistryEntry.availability_status == "available",
                        ModelRegistryEntry.is_verified.is_(True),
                    )
                )
                or 0
            ),
        }

    @staticmethod
    def register_model(
        db: Session,
        *,
        actor: User,
        settings: Settings,
        model_id: str,
        name: str,
        architecture: str,
        task_type: str,
        class_labels: List[str],
        framework: str,
        checkpoint_path: str,
        sha256_checksum: Optional[str],
        image_size: int,
        resize_size: int,
        preprocess_mode: str,
        normalize_mode: str,
        version: str,
        notes: str = "",
        ip_address: Optional[str] = None,
    ) -> ModelRegistryEntry:
        if ModelRepository.get_by_model_id(db, model_id) is not None:
            raise ConflictError(f"Model '{model_id}' already exists.")

        raw_ckpt = Path(checkpoint_path)
        if not raw_ckpt.is_absolute():
            resolved = (settings.repo_root / raw_ckpt).resolve()
            if not resolved.is_relative_to(settings.repo_root.resolve()):
                raise ValidationPlatformError("Relative checkpoint_path must stay within repository root.")
        pp = PreprocessConfig(
            image_size=image_size,
            resize_size=max(resize_size, image_size) if preprocess_mode == "resize_crop" else image_size,
            mode=preprocess_mode,
            normalize_mode=normalize_mode,
        )
        spec = ModelSpec(
            model_id=model_id,
            display_name=name,
            version=version,
            architecture=architecture,
            backend=framework,
            num_classes=len(class_labels),
            labels=list(class_labels),
            checkpoint_path=checkpoint_path,
            expected_sha256=sha256_checksum,
            preprocess=pp,
            notes=notes,
        )
        verified = False
        reason: Optional[str] = None
        actual_sha = sha256_checksum
        try:
            bundle = load_verified_model(spec=spec, repo_root=settings.repo_root, device="cpu", verify_sha256=bool(sha256_checksum))
            verified = True
            actual_sha = bundle.verified_sha256
        except Exception as exc:  # noqa: BLE001
            verified = False
            reason = str(exc)

        entry = ModelRegistryEntry(
            model_id=model_id,
            name=name,
            architecture=architecture,
            task_type=task_type,
            supported_class_count=len(class_labels),
            class_labels=list(class_labels),
            framework=framework,
            checkpoint_path=checkpoint_path,
            sha256_checksum=actual_sha,
            input_dimensions={"width": image_size, "height": image_size, "channels": 3},
            preprocess_config=pp.to_dict(),
            availability_status="available" if verified else "unavailable",
            unavailable_reason=None if verified else reason,
            version=version,
            is_default=False,
            is_verified=verified,
            metadata_json={"notes": notes, "registered_by": actor.public_id},
        )
        db.add(entry)
        UsageAndAuditRepository.add_audit_log(
            db,
            actor_user_id=actor.id,
            action="admin.model_registered",
            resource_type="model",
            resource_id=model_id,
            details={"verified": verified, "framework": framework},
            ip_address=ip_address,
        )
        db.flush()
        db.refresh(entry)
        return entry

    @staticmethod
    def list_audit_logs(db: Session, limit: int = 100) -> List[AuditLog]:
        return UsageAndAuditRepository.list_audit_logs(db, limit=limit)

    @staticmethod
    def list_usage_records(db: Session, limit: int = 100) -> List[UsageRecord]:
        return list(db.scalars(select(UsageRecord).order_by(UsageRecord.created_at.desc()).limit(limit)))
