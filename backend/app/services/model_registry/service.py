"""Model registry service enforcing honest verified-only availability checks."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import importlib.util

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import ModelUnavailableError, NotFoundError
from backend.app.models.entities import ModelRegistryEntry
from backend.app.repositories.platform_repos import ModelRepository
from skin_cancer_pipeline.inference.preprocess import compute_file_sha256


class PlatformModelRegistryService:
    """Queries and verifies registered AI/ML models against live filesystem & runtime state."""

    @staticmethod
    def list_models(db: Session, *, include_unavailable: bool = True) -> List[ModelRegistryEntry]:
        return ModelRepository.list_all(db, include_unavailable=include_unavailable)

    @staticmethod
    def get_model(db: Session, *, model_id: str) -> ModelRegistryEntry:
        entry = ModelRepository.get_by_model_id(db, model_id)
        if entry is None:
            raise NotFoundError(f"Model '{model_id}' is not registered.")
        return entry

    @staticmethod
    def resolve_available_model(db: Session, *, model_id: Optional[str]) -> ModelRegistryEntry:
        if model_id:
            entry = ModelRepository.get_by_model_id(db, model_id)
            if entry is None:
                raise NotFoundError(f"Model '{model_id}' is not registered.")
            if entry.availability_status != "available" or not entry.is_verified:
                raise ModelUnavailableError(
                    entry.unavailable_reason or f"Model '{model_id}' is currently unavailable."
                )
            return entry

        default_entry = ModelRepository.get_default_available(db)
        if default_entry is None:
            raise ModelUnavailableError("No verified models are currently available for inference.")
        return default_entry

    @staticmethod
    def inspect_live_status(entry: ModelRegistryEntry, settings: Settings) -> Dict[str, object]:
        raw_path = Path(entry.checkpoint_path)
        resolved = raw_path if raw_path.is_absolute() else (settings.repo_root / raw_path).resolve()
        file_exists = resolved.is_file()
        runtime_ready = file_exists
        reason = entry.unavailable_reason

        if not file_exists:
            runtime_ready = False
            reason = reason or f"Checkpoint file not found on disk: {entry.checkpoint_path}"
        elif entry.framework == "keras":
            if importlib.util.find_spec("tensorflow") is None:
                runtime_ready = False
                reason = reason or "TensorFlow runtime (>=2.16 / Keras 3) is not installed."
        elif entry.sha256_checksum and settings.checkpoint_verify_sha256:
            actual = compute_file_sha256(resolved)
            if actual != entry.sha256_checksum.strip().lower():
                runtime_ready = False
                reason = "Checkpoint SHA-256 verification mismatch."

        return {
            "model_id": entry.model_id,
            "availability_status": "available" if (entry.availability_status == "available" and runtime_ready) else "unavailable",
            "is_verified": bool(entry.is_verified and runtime_ready),
            "checkpoint_exists": file_exists,
            "runtime_ready": runtime_ready,
            "sha256_checksum": entry.sha256_checksum,
            "reason": None if (entry.availability_status == "available" and runtime_ready) else reason,
            "checked_at": datetime.now(timezone.utc),
        }
