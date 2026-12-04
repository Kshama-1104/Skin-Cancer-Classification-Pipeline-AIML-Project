"""Centralized model registry managing architecture mappings, labels, and artifact integrity."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from skin_cancer_pipeline.exceptions import ConfigurationError, ModelNotReadyError
from skin_cancer_pipeline.inference.preprocess import PreprocessConfig, compute_file_sha256


SUPPORTED_BACKENDS = ("pytorch_state_dict", "torchscript", "keras")


@dataclass
class ModelSpec:
    """Metadata describing a registered model artifact and its preprocessing/label contract."""

    model_id: str
    display_name: str
    version: str
    architecture: str
    backend: str
    num_classes: int
    labels: List[str]
    checkpoint_path: str
    expected_sha256: Optional[str] = None
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    notes: str = ""

    def validate(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ConfigurationError("ModelSpec.model_id must be non-empty")
        if self.backend not in SUPPORTED_BACKENDS:
            raise ConfigurationError(f"Unsupported backend={self.backend!r}; expected {SUPPORTED_BACKENDS}")
        if self.num_classes < 2:
            raise ConfigurationError(f"ModelSpec.num_classes must be >= 2, got {self.num_classes}")
        if len(self.labels) != self.num_classes:
            raise ConfigurationError(
                f"ModelSpec '{self.model_id}' labels length ({len(self.labels)}) != num_classes ({self.num_classes})"
            )

    def resolve_path(self, repo_root: Optional[Path] = None) -> Path:
        raw = Path(self.checkpoint_path)
        if raw.is_absolute() or repo_root is None:
            return raw
        return (repo_root / raw).resolve()

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["preprocess"] = self.preprocess.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelSpec":
        pp = dict(data.get("preprocess", {}))
        if "mean" in pp and isinstance(pp["mean"], list):
            pp["mean"] = tuple(pp["mean"])
        if "std" in pp and isinstance(pp["std"], list):
            pp["std"] = tuple(pp["std"])
        spec = cls(
            model_id=str(data["model_id"]),
            display_name=str(data.get("display_name", data["model_id"])),
            version=str(data.get("version", "0.0.0")),
            architecture=str(data["architecture"]),
            backend=str(data["backend"]),
            num_classes=int(data["num_classes"]),
            labels=[str(lbl) for lbl in data["labels"]],
            checkpoint_path=str(data["checkpoint_path"]),
            expected_sha256=data.get("expected_sha256"),
            preprocess=PreprocessConfig(**pp),
            notes=str(data.get("notes", "")),
        )
        spec.validate()
        return spec


class ModelRegistry:
    """In-memory and JSON-backed registry of verified model specifications."""

    def __init__(
        self,
        models: Optional[Dict[str, ModelSpec]] = None,
        default_model_id: Optional[str] = None,
        repo_root: Optional[str | Path] = None,
    ) -> None:
        self._models: Dict[str, ModelSpec] = dict(models or {})
        self.default_model_id = default_model_id
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else Path.cwd().resolve()

    @classmethod
    def load(
        cls,
        registry_path: str | Path = "models/registry.json",
        repo_root: Optional[str | Path] = None,
    ) -> "ModelRegistry":
        path = Path(registry_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model registry manifest not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        root = Path(repo_root).resolve() if repo_root is not None else path.resolve().parent.parent
        models: Dict[str, ModelSpec] = {}
        for item in raw.get("models", []):
            spec = ModelSpec.from_dict(item)
            models[spec.model_id] = spec
        return cls(
            models=models,
            default_model_id=raw.get("default_model_id"),
            repo_root=root,
        )

    def save(self, registry_path: str | Path) -> Path:
        target = Path(registry_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "default_model_id": self.default_model_id,
            "models": [spec.to_dict() for spec in self._models.values()],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def register(self, spec: ModelSpec, set_default: bool = False) -> None:
        spec.validate()
        self._models[spec.model_id] = spec
        if set_default or self.default_model_id is None:
            self.default_model_id = spec.model_id

    def get(self, model_id: Optional[str] = None) -> ModelSpec:
        target_id = model_id or self.default_model_id
        if not target_id:
            raise ModelNotReadyError("No model_id specified and registry has no default_model_id")
        if target_id not in self._models:
            raise ModelNotReadyError(f"Model '{target_id}' is not registered")
        return self._models[target_id]

    def list_models(self) -> List[ModelSpec]:
        return list(self._models.values())

    def check_availability(self, model_id: str, verify_hash: bool = False) -> Dict[str, Any]:
        """Inspect artifact existence, runtime backend availability, and optional SHA-256."""
        spec = self.get(model_id)
        artifact_path = spec.resolve_path(self.repo_root)
        file_exists = artifact_path.is_file()
        backend_available = True
        reason: Optional[str] = None

        if not file_exists:
            backend_available = False
            reason = f"Checkpoint file not found: {artifact_path}"
        elif spec.backend == "keras":
            has_tf = importlib.util.find_spec("tensorflow") is not None
            if not has_tf:
                backend_available = False
                reason = "TensorFlow runtime is not installed in the current environment"

        actual_sha256: Optional[str] = None
        sha_match: Optional[bool] = None
        if file_exists and verify_hash:
            actual_sha256 = compute_file_sha256(artifact_path)
            if spec.expected_sha256:
                sha_match = actual_sha256 == spec.expected_sha256.strip().lower()
                if not sha_match:
                    backend_available = False
                    reason = (
                        f"SHA-256 mismatch for {artifact_path.name}: "
                        f"expected {spec.expected_sha256}, got {actual_sha256}"
                    )

        return {
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "version": spec.version,
            "architecture": spec.architecture,
            "backend": spec.backend,
            "num_classes": spec.num_classes,
            "labels": spec.labels,
            "checkpoint_path": str(artifact_path),
            "file_exists": file_exists,
            "ready": file_exists and backend_available,
            "expected_sha256": spec.expected_sha256,
            "actual_sha256": actual_sha256,
            "sha256_verified": sha_match,
            "reason": reason,
            "notes": spec.notes,
        }
