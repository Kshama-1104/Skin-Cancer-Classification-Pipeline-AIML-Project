"""Idempotent seeding of roles, subscription plans, and repository-verified models."""

from __future__ import annotations

from typing import Dict

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.models.entities import ModelRegistryEntry, Role, SubscriptionPlan
from skin_cancer_pipeline.inference.loader import load_verified_model
from skin_cancer_pipeline.inference.registry import ModelRegistry as PipelineModelRegistry


ROLE_DEFINITIONS: Dict[str, str] = {
    "developer": "External application developer consuming classification and preprocessing APIs.",
    "researcher": "Research user accessing evaluation metrics, experiments, and metaheuristic optimization.",
    "admin": "Platform administrator managing users, plans, models, jobs, and audit logs.",
}

PLAN_DEFINITIONS = (
    {
        "code": "FREE",
        "name": "Free Tier",
        "monthly_request_limit": 500,
        "rate_limit_per_minute": 20,
        "concurrent_limit": 2,
        "max_optimization_jobs_per_month": 0,
        "allow_research_endpoints": False,
        "allow_optimization_endpoints": False,
        "price_cents_monthly": 0,
        "features_json": {"classification": True, "preprocessing": True, "research": False, "optimization": False},
    },
    {
        "code": "DEVELOPER",
        "name": "Developer Tier",
        "monthly_request_limit": 10000,
        "rate_limit_per_minute": 60,
        "concurrent_limit": 5,
        "max_optimization_jobs_per_month": 10,
        "allow_research_endpoints": False,
        "allow_optimization_endpoints": True,
        "price_cents_monthly": 2900,
        "features_json": {"classification": True, "preprocessing": True, "enhancement": True, "analytics": True},
    },
    {
        "code": "RESEARCH",
        "name": "Research Tier",
        "monthly_request_limit": 50000,
        "rate_limit_per_minute": 120,
        "concurrent_limit": 8,
        "max_optimization_jobs_per_month": 100,
        "allow_research_endpoints": True,
        "allow_optimization_endpoints": True,
        "price_cents_monthly": 4900,
        "features_json": {"classification": True, "research": True, "optimization": True, "ablation": True},
    },
    {
        "code": "ENTERPRISE",
        "name": "Enterprise Tier",
        "monthly_request_limit": 1000000,
        "rate_limit_per_minute": 600,
        "concurrent_limit": 25,
        "max_optimization_jobs_per_month": 2000,
        "allow_research_endpoints": True,
        "allow_optimization_endpoints": True,
        "price_cents_monthly": 0,
        "features_json": {"classification": True, "research": True, "optimization": True, "custom_models": True},
    },
)

UNAVAILABLE_RESEARCH_TRACKS = (
    {
        "model_id": "meta_vit_14class_37k",
        "name": "Meta-ViT Base Patch16 224 (14-Class Dermatological)",
        "architecture": "vit_base_patch16_224",
        "task_type": "multiclass_classification",
        "supported_class_count": 14,
        "class_labels": [
            "AK", "BCC", "BKL", "Chickenpox", "Cowpox", "DF", "HFMD",
            "Healthy", "MEL", "Measles", "Monkeypox", "NV", "SCC", "VASL",
        ],
        "framework": "pytorch_timm",
        "checkpoint_path": "37k dataset train models/91.11% 37k/",
        "sha256_checksum": None,
        "input_dimensions": {"width": 224, "height": 224, "channels": 3},
        "preprocess_config": {"image_size": 224, "resize_size": 256, "mode": "resize_crop", "normalize_mode": "imagenet"},
        "version": "0.5.0",
        "reason": "Training notebooks exist under 37k dataset train models/, but serialized weights are excluded from Git.",
    },
    {
        "model_id": "derma_vit_224_binary",
        "name": "DermaViT224 (Binary Research Architecture)",
        "architecture": "vit_base_patch16_224",
        "task_type": "binary_classification",
        "supported_class_count": 2,
        "class_labels": ["benign", "malignant"],
        "framework": "pytorch_timm",
        "checkpoint_path": "CBAM and other/Derma vit 91.97%/",
        "sha256_checksum": None,
        "input_dimensions": {"width": 224, "height": 224, "channels": 3},
        "preprocess_config": {"image_size": 224, "resize_size": 256, "mode": "resize_crop", "normalize_mode": "imagenet"},
        "version": "0.4.0",
        "reason": "Research notebook exists without serialized checkpoint weights in Git.",
    },
    {
        "model_id": "swin_base_224_amp_focal",
        "name": "Swin-Base Patch4 Window7 224 (AMP + FocalLoss)",
        "architecture": "swin_base_patch4_window7_224",
        "task_type": "binary_classification",
        "supported_class_count": 2,
        "class_labels": ["benign", "malignant"],
        "framework": "pytorch_timm",
        "checkpoint_path": "CBAM and other/Swin + AMP 91.36%/",
        "sha256_checksum": None,
        "input_dimensions": {"width": 224, "height": 224, "channels": 3},
        "preprocess_config": {"image_size": 224, "resize_size": 256, "mode": "resize_crop", "normalize_mode": "imagenet"},
        "version": "0.4.0",
        "reason": "Experiment notebook exists without serialized checkpoint weights in Git.",
    },
    {
        "model_id": "resnet50_cbam_binary",
        "name": "ResNet50 + CBAM Attention (Binary)",
        "architecture": "resnet50_cbam",
        "task_type": "binary_classification",
        "supported_class_count": 2,
        "class_labels": ["benign", "malignant"],
        "framework": "pytorch",
        "checkpoint_path": "CBAM and other/resnet + CBAM 90.76%/",
        "sha256_checksum": None,
        "input_dimensions": {"width": 224, "height": 224, "channels": 3},
        "preprocess_config": {"image_size": 224, "resize_size": 256, "mode": "resize_crop", "normalize_mode": "imagenet"},
        "version": "0.4.0",
        "reason": "CBAM attention architecture is implemented in skin_cancer_pipeline, but pre-trained weights are absent in Git.",
    },
)


def seed_roles(db: Session) -> None:
    for role_name, desc in ROLE_DEFINITIONS.items():
        existing = db.scalar(select(Role).where(Role.name == role_name))
        if existing is None:
            db.add(Role(name=role_name, description=desc))
    db.flush()


def seed_plans(db: Session) -> None:
    for plan_data in PLAN_DEFINITIONS:
        existing = db.scalar(select(SubscriptionPlan).where(SubscriptionPlan.code == plan_data["code"]))
        if existing is None:
            db.add(SubscriptionPlan(**plan_data))
    db.flush()


def sync_verified_models(db: Session, settings: Settings) -> None:
    """Inspect actual repository checkpoints and register ONLY verified ready models as available."""
    reg_path = settings.resolved_registry_path
    if reg_path.is_file():
        pipeline_reg = PipelineModelRegistry.load(reg_path, repo_root=settings.repo_root)
        for spec in pipeline_reg.list_models():
            avail = pipeline_reg.check_availability(spec.model_id, verify_hash=settings.checkpoint_verify_sha256)
            verified_load = False
            reason = avail.get("reason")
            if avail.get("ready"):
                try:
                    load_verified_model(
                        spec=spec,
                        repo_root=settings.repo_root,
                        device="cpu",
                        verify_sha256=settings.checkpoint_verify_sha256,
                    )
                    verified_load = True
                except Exception as exc:  # noqa: BLE001
                    verified_load = False
                    reason = str(exc)

            status = "available" if verified_load else "unavailable"
            existing = db.scalar(select(ModelRegistryEntry).where(ModelRegistryEntry.model_id == spec.model_id))
            values = {
                "name": spec.display_name,
                "architecture": spec.architecture,
                "task_type": "binary_classification" if spec.num_classes == 2 else "multiclass_classification",
                "supported_class_count": spec.num_classes,
                "class_labels": list(spec.labels),
                "framework": spec.backend,
                "checkpoint_path": spec.checkpoint_path,
                "sha256_checksum": spec.expected_sha256,
                "input_dimensions": {
                    "width": spec.preprocess.image_size,
                    "height": spec.preprocess.image_size,
                    "channels": 3,
                },
                "preprocess_config": spec.preprocess.to_dict(),
                "availability_status": status,
                "unavailable_reason": None if verified_load else reason,
                "version": spec.version,
                "is_default": (spec.model_id == pipeline_reg.default_model_id),
                "is_verified": verified_load,
                "metadata_json": {"notes": spec.notes, "source_manifest": "models/registry.json"},
            }
            if existing is None:
                db.add(ModelRegistryEntry(model_id=spec.model_id, **values))
            else:
                for k, v in values.items():
                    setattr(existing, k, v)

    for track in UNAVAILABLE_RESEARCH_TRACKS:
        existing = db.scalar(select(ModelRegistryEntry).where(ModelRegistryEntry.model_id == track["model_id"]))
        if existing is None:
            db.add(
                ModelRegistryEntry(
                    model_id=track["model_id"],
                    name=track["name"],
                    architecture=track["architecture"],
                    task_type=track["task_type"],
                    supported_class_count=track["supported_class_count"],
                    class_labels=track["class_labels"],
                    framework=track["framework"],
                    checkpoint_path=track["checkpoint_path"],
                    sha256_checksum=track["sha256_checksum"],
                    input_dimensions=track["input_dimensions"],
                    preprocess_config=track["preprocess_config"],
                    availability_status="unavailable",
                    unavailable_reason=track["reason"],
                    version=track["version"],
                    is_default=False,
                    is_verified=False,
                    metadata_json={"notes": track["reason"], "source_manifest": "repository_research_tracks"},
                )
            )
    db.flush()


def seed_platform_defaults(db: Session, settings: Settings) -> None:
    seed_roles(db)
    seed_plans(db)
    sync_verified_models(db, settings)
    db.commit()
