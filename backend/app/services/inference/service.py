"""Verified classification inference adapter with upload hardening, timeouts, and telemetry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import threading
import time
from typing import Dict, Optional, Tuple
import uuid

from PIL import Image
from sqlalchemy.orm import Session
import torch

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ModelUnavailableError,
    PayloadTooLargeError,
    TimeoutPlatformError,
    ValidationPlatformError,
)
from backend.app.models.entities import ModelRegistryEntry
from backend.app.repositories.platform_repos import UsageAndAuditRepository
from backend.app.services.model_registry.service import PlatformModelRegistryService
from skin_cancer_pipeline.inference.loader import LoadedModelBundle, load_verified_model
from skin_cancer_pipeline.inference.preprocess import PreprocessConfig, preprocess_pil_image
from skin_cancer_pipeline.inference.registry import ModelSpec


ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ValidatedUpload:
    """In-memory validated image payload (never leaks server paths or persists raw bytes)."""

    image: Image.Image
    sha256: str
    width: int
    height: int
    image_format: str


def validate_and_decode_upload(
    *,
    filename: Optional[str],
    raw_bytes: bytes,
    settings: Settings,
) -> ValidatedUpload:
    """Validate upload extension, payload size, dimension limits, and decode safely in memory."""
    if not filename:
        raise ValidationPlatformError("Uploaded file must include a filename.")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationPlatformError(
            f"Unsupported image extension '{suffix}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}"
        )
    if not raw_bytes:
        raise ValidationPlatformError("Uploaded image payload is empty.")
    if len(raw_bytes) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            f"Image payload exceeds limit of {settings.max_upload_bytes} bytes."
        )

    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    sha = hashlib.sha256(raw_bytes).hexdigest()

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as loaded:
            loaded.load()
            width, height = loaded.size
            fmt = str(loaded.format or suffix.lstrip(".").upper())
            if width < 8 or height < 8:
                raise ValidationPlatformError(f"Image dimensions ({width}x{height}) are too small (min 8x8).")
            if width > settings.max_image_dimension or height > settings.max_image_dimension:
                raise ValidationPlatformError(
                    f"Image dimensions ({width}x{height}) exceed limit ({settings.max_image_dimension})."
                )
            rgb = loaded.convert("RGB")
    except (ValidationPlatformError, PayloadTooLargeError):
        raise
    except Image.DecompressionBombError as exc:
        raise PayloadTooLargeError("Image exceeds safe decompression pixel ceiling.") from exc
    except Exception as exc:
        raise ValidationPlatformError(f"Corrupt or unsupported image file: {exc}") from exc

    return ValidatedUpload(image=rgb, sha256=sha, width=width, height=height, image_format=fmt)


class PlatformInferenceManager:
    """Thread-safe cache and execution boundary around verified skin_cancer_pipeline loaders."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._cache: Dict[str, LoadedModelBundle] = {}
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="inference")

    def _entry_to_spec(self, entry: ModelRegistryEntry) -> ModelSpec:
        pp = dict(entry.preprocess_config or {})
        if "mean" in pp and isinstance(pp["mean"], list):
            pp["mean"] = tuple(pp["mean"])
        if "std" in pp and isinstance(pp["std"], list):
            pp["std"] = tuple(pp["std"])
        return ModelSpec(
            model_id=entry.model_id,
            display_name=entry.name,
            version=entry.version,
            architecture=entry.architecture,
            backend=entry.framework,
            num_classes=entry.supported_class_count,
            labels=list(entry.class_labels),
            checkpoint_path=entry.checkpoint_path,
            expected_sha256=entry.sha256_checksum,
            preprocess=PreprocessConfig(**pp),
            notes=str((entry.metadata_json or {}).get("notes", "")),
        )

    def get_bundle(self, entry: ModelRegistryEntry) -> LoadedModelBundle:
        with self._lock:
            cached = self._cache.get(entry.model_id)
            if cached is not None:
                return cached
            try:
                spec = self._entry_to_spec(entry)
                dev = "cuda" if (self.settings.torch_device == "auto" and torch.cuda.is_available()) else "cpu"
                bundle = load_verified_model(
                    spec=spec,
                    repo_root=self.settings.repo_root,
                    device=dev,
                    verify_sha256=self.settings.checkpoint_verify_sha256,
                )
            except Exception as exc:
                raise ModelUnavailableError(f"Failed loading verified model '{entry.model_id}': {exc}") from exc
            self._cache[entry.model_id] = bundle
            return bundle

    def classify(
        self,
        db: Session,
        *,
        user_id: int,
        api_key_id: Optional[int],
        request_id: str,
        upload: ValidatedUpload,
        model_id: Optional[str] = None,
        preprocess_override_mode: Optional[str] = None,
    ) -> Dict[str, object]:
        entry = PlatformModelRegistryService.resolve_available_model(db, model_id=model_id)
        bundle = self.get_bundle(entry)
        pp_cfg = bundle.spec.preprocess
        if preprocess_override_mode and preprocess_override_mode in ("resize_crop", "direct_resize"):
            pp_cfg = PreprocessConfig(
                image_size=pp_cfg.image_size,
                resize_size=max(pp_cfg.resize_size, pp_cfg.image_size) if preprocess_override_mode == "resize_crop" else pp_cfg.image_size,
                mode=preprocess_override_mode,
                normalize_mode=pp_cfg.normalize_mode,
                mean=pp_cfg.mean,
                std=pp_cfg.std,
            )

        def _forward() -> Tuple[int, float, Dict[str, float]]:
            tensor = preprocess_pil_image(upload.image, pp_cfg).to(bundle.device)
            with torch.no_grad():
                logits = bundle.module(tensor)
            logits_1d = logits[0] if logits.ndim == 2 else logits
            probs = torch.softmax(logits_1d, dim=0)
            score, idx = torch.max(probs, dim=0)
            prob_map = {
                bundle.spec.labels[i]: round(float(probs[i].item()), 6)
                for i in range(len(bundle.spec.labels))
            }
            return int(idx.item()), float(score.item()), prob_map

        t0 = time.perf_counter()
        future = self._executor.submit(_forward)
        try:
            pred_idx, conf, prob_map = future.result(timeout=self.settings.inference_timeout_seconds)
        except FuturesTimeoutError as exc:
            future.cancel()
            raise TimeoutPlatformError("Classification request exceeded configured execution timeout.") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        predicted_label = bundle.spec.labels[pred_idx]

        UsageAndAuditRepository.record_prediction(
            db,
            request_id=request_id or str(uuid.uuid4()),
            user_id=user_id,
            api_key_id=api_key_id,
            model_id=entry.model_id,
            model_version=entry.version,
            predicted_class=predicted_label,
            confidence_score=conf,
            probabilities_json=prob_map,
            image_sha256=upload.sha256,
            image_width=upload.width,
            image_height=upload.height,
            image_format=upload.image_format,
            processing_time_ms=elapsed_ms,
            status="completed",
        )

        return {
            "request_id": request_id,
            "model_id": entry.model_id,
            "model_version": entry.version,
            "architecture": entry.architecture,
            "predicted_class": predicted_label,
            "predicted_index": pred_idx,
            "class_probabilities": prob_map,
            "confidence_score": conf,
            "processing_time_ms": round(elapsed_ms, 3),
            "timestamp": datetime.now(timezone.utc),
        }
