"""Preprocessing, image enhancement, and ephemeral owner-scoped artifact storage."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, Tuple
import uuid

import numpy as np
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.exceptions import NotFoundError, ValidationPlatformError
from backend.app.services.inference.service import ValidatedUpload
from skin_cancer_pipeline.inference.preprocess import (
    PreprocessConfig,
    preprocess_pil_to_chw,
    resize_shorter_edge_and_center_crop,
)
from skin_cancer_pipeline.optimization.enhancement import (
    EnhancementParams,
    PARAM_SPECS,
    apply_enhancement_pil,
)
from skin_cancer_pipeline.optimization.fitness import compute_image_quality_metrics


class ImageProcessingService:
    """Executes verified preprocessing and HPO enhancement transforms on uploaded images."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.artifact_root = Path(settings.artifact_storage_dir).resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def list_enhancement_methods() -> list[Dict[str, Any]]:
        return [
            {
                "name": "metaheuristic_11param_enhancement",
                "parameter_count": len(PARAM_SPECS),
                "parameters": PARAM_SPECS,
                "description": (
                    "Deterministic 11-parameter dermatological image enhancement pipeline combining luminance CLAHE, "
                    "RGB/HSV color jitter, spatial Gaussian smoothing, unsharp masking, and optional seeded noise."
                ),
            }
        ]

    def _save_owner_artifact(self, image: Image.Image, owner_public_id: str) -> str:
        safe_owner = "".join(ch for ch in owner_public_id if ch.isalnum() or ch in ("-", "_"))
        artifact_id = f"{safe_owner}_{uuid.uuid4().hex}"
        target = (self.artifact_root / f"{artifact_id}.png").resolve()
        if target.parent != self.artifact_root:
            raise ValidationPlatformError("Invalid artifact path.")
        image.save(target, format="PNG")
        return artifact_id

    def resolve_owner_artifact(self, artifact_id: str, owner_public_id: str) -> Path:
        safe_owner = "".join(ch for ch in owner_public_id if ch.isalnum() or ch in ("-", "_"))
        if not artifact_id.startswith(f"{safe_owner}_") or any(sep in artifact_id for sep in ("/", "\\", "..")):
            raise NotFoundError("Requested processed image artifact was not found.")
        target = (self.artifact_root / f"{artifact_id}.png").resolve()
        if target.parent != self.artifact_root or not target.is_file():
            raise NotFoundError("Requested processed image artifact was not found.")
        return target

    def preprocess(
        self,
        *,
        upload: ValidatedUpload,
        owner_public_id: str,
        request_id: str,
        image_size: int = 224,
        resize_size: int = 256,
        mode: str = "resize_crop",
        normalize_mode: str = "imagenet",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            cfg = PreprocessConfig(
                image_size=image_size,
                resize_size=max(resize_size, image_size) if mode == "resize_crop" else image_size,
                mode=mode,
                normalize_mode=normalize_mode,
            )
        except Exception as exc:
            raise ValidationPlatformError(str(exc)) from exc

        tensor = preprocess_pil_to_chw(upload.image, cfg)
        if cfg.mode == "resize_crop":
            preview_img = resize_shorter_edge_and_center_crop(upload.image, cfg.resize_size, cfg.image_size)
        else:
            preview_img = upload.image.resize((cfg.image_size, cfg.image_size))
        artifact_id = self._save_owner_artifact(preview_img, owner_public_id)

        means = [round(float(tensor[c].mean().item()), 5) for c in range(3)]
        stds = [round(float(tensor[c].std().item()), 5) for c in range(3)]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "request_id": request_id,
            "mode": cfg.mode,
            "normalize_mode": cfg.normalize_mode,
            "image_size": cfg.image_size,
            "resize_size": cfg.resize_size,
            "original_dimensions": {"width": upload.width, "height": upload.height},
            "output_tensor_shape": list(tensor.shape),
            "channel_stats": {"mean": means, "std": stds},
            "preview_artifact_id": artifact_id,
            "download_url": f"{self.settings.api_v1_prefix}/images/artifacts/{artifact_id}",
            "processing_time_ms": round(elapsed_ms, 3),
        }

    def enhance(
        self,
        *,
        upload: ValidatedUpload,
        owner_public_id: str,
        request_id: str,
        params: EnhancementParams,
        seed: int = 42,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        orig_arr = np.asarray(upload.image, dtype=np.uint8)
        e_b, c_b, g_b = compute_image_quality_metrics(orig_arr)
        enhanced_pil = apply_enhancement_pil(upload.image, params, seed=seed)
        enh_arr = np.asarray(enhanced_pil, dtype=np.uint8)
        e_a, c_a, g_a = compute_image_quality_metrics(enh_arr)
        artifact_id = self._save_owner_artifact(enhanced_pil, owner_public_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "request_id": request_id,
            "artifact_id": artifact_id,
            "download_url": f"{self.settings.api_v1_prefix}/images/artifacts/{artifact_id}",
            "image_dimensions": {"width": enhanced_pil.width, "height": enhanced_pil.height},
            "quality_metrics_before": {"entropy": round(e_b, 4), "contrast": round(c_b, 4), "edge": round(g_b, 4)},
            "quality_metrics_after": {"entropy": round(e_a, 4), "contrast": round(c_a, 4), "edge": round(g_a, 4)},
            "parameters_applied": params.to_dict(),
            "processing_time_ms": round(elapsed_ms, 3),
        }
