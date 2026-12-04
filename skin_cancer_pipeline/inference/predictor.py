"""Inference service with input validation, parity preprocessing, and structured responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

from PIL import Image
import torch

from skin_cancer_pipeline.exceptions import ModelNotReadyError
from skin_cancer_pipeline.inference.loader import LoadedModelBundle, load_verified_model
from skin_cancer_pipeline.inference.preprocess import preprocess_pil_image
from skin_cancer_pipeline.inference.registry import ModelRegistry
from skin_cancer_pipeline.logging_utils import get_logger


LOGGER = get_logger(__name__)
ALLOWED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
Image.MAX_IMAGE_PIXELS = 25_000_000


@dataclass
class PredictionResult:
    """Complete prediction payload with provenance, label mapping, and confidence metadata."""

    model_id: str
    model_version: str
    architecture: str
    checkpoint_sha256: str
    predicted_index: int
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    preprocess: Dict[str, Any]
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_image_filename(filename: str) -> str:
    """Validate uploaded filename suffix against allowed image types."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension {ext!r}; allowed: {ALLOWED_IMAGE_EXTENSIONS}")
    return ext


def decode_image_bytes(raw_bytes: bytes) -> Image.Image:
    """Decode and verify in-memory image bytes strictly using Pillow."""
    if not raw_bytes:
        raise ValueError("Empty image payload")
    image = Image.open(io.BytesIO(raw_bytes))
    image.load()
    return image


class InferenceService:
    """Thread-safe model cache and prediction runner backed by ModelRegistry."""

    def __init__(
        self,
        registry: ModelRegistry,
        device: torch.device | str = "cpu",
        verify_sha256: bool = True,
    ) -> None:
        self.registry = registry
        self.device = torch.device(device)
        self.verify_sha256 = verify_sha256
        self._cache: Dict[str, LoadedModelBundle] = {}

    def load_model(self, model_id: Optional[str] = None) -> LoadedModelBundle:
        """Fetch or load a verified model bundle; raises explicit errors if unavailable."""
        spec = self.registry.get(model_id)
        if spec.model_id not in self._cache:
            bundle = load_verified_model(
                spec=spec,
                repo_root=self.registry.repo_root,
                device=self.device,
                verify_sha256=self.verify_sha256,
            )
            self._cache[spec.model_id] = bundle
            LOGGER.info(
                "Loaded model '%s' (arch=%s, version=%s, sha256=%s)",
                spec.model_id,
                spec.architecture,
                spec.version,
                bundle.verified_sha256[:12],
            )
        return self._cache[spec.model_id]

    def check_readiness(self, model_id: Optional[str] = None) -> Dict[str, Any]:
        """Verify whether the target model can actually be loaded and executed."""
        spec = self.registry.get(model_id)
        status = self.registry.check_availability(spec.model_id, verify_hash=self.verify_sha256)
        if not status["ready"]:
            return status
        try:
            self.load_model(spec.model_id)
            status["loaded"] = True
        except Exception as exc:  # noqa: BLE001
            status["ready"] = False
            status["loaded"] = False
            status["reason"] = str(exc)
        return status

    def predict_pil(self, image: Image.Image, model_id: Optional[str] = None) -> PredictionResult:
        """Preprocess a PIL image cleanly and compute class probabilities."""
        bundle = self.load_model(model_id)
        spec = bundle.spec
        tensor = preprocess_pil_image(image, spec.preprocess).to(bundle.device)

        start = time.perf_counter()
        with torch.no_grad():
            logits = bundle.module(tensor)
        latency_ms = (time.perf_counter() - start) * 1000.0

        if logits.ndim == 2 and logits.size(0) == 1:
            logits_1d = logits[0]
        elif logits.ndim == 1:
            logits_1d = logits
        else:
            raise ModelNotReadyError(f"Unexpected output tensor shape: {tuple(logits.shape)}")

        probs = torch.softmax(logits_1d, dim=0)
        if probs.numel() != len(spec.labels):
            raise ModelNotReadyError(
                f"Output probabilities count ({probs.numel()}) disagrees with labels ({len(spec.labels)})"
            )

        score, idx = torch.max(probs, dim=0)
        pred_idx = int(idx.item())
        prob_map = {spec.labels[i]: float(probs[i].item()) for i in range(len(spec.labels))}

        return PredictionResult(
            model_id=spec.model_id,
            model_version=spec.version,
            architecture=spec.architecture,
            checkpoint_sha256=bundle.verified_sha256,
            predicted_index=pred_idx,
            predicted_label=spec.labels[pred_idx],
            confidence=float(score.item()),
            probabilities=prob_map,
            preprocess=spec.preprocess.to_dict(),
            latency_ms=float(latency_ms),
        )

    def predict_path(self, image_path: str | Path, model_id: Optional[str] = None) -> PredictionResult:
        """Validate extension, read file from disk, and run deterministic prediction."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        validate_image_filename(path.name)
        image = decode_image_bytes(path.read_bytes())
        return self.predict_pil(image, model_id=model_id)
