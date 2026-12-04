"""No-reference dermatological image quality metrics and HPO fitness evaluator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import sobel

from skin_cancer_pipeline.exceptions import OptimizationError
from skin_cancer_pipeline.optimization.enhancement import (
    EnhancementParams,
    IMAGE_EXTENSIONS,
    decode_vector,
    enhance_image_array,
)


@dataclass(frozen=True)
class FitnessWeights:
    """Weights over relative gains `(entropy, contrast, edge_density)`."""

    entropy: float = 0.45
    contrast: float = 0.30
    edge: float = 0.25

    def as_array(self) -> np.ndarray:
        return np.array([self.entropy, self.contrast, self.edge], dtype=np.float64)


def compute_image_quality_metrics(rgb: np.ndarray) -> Tuple[float, float, float]:
    """Compute `(shannon_entropy, contrast_std, mean_sobel_edge)` on RGB image."""
    gray_f = (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    )
    gray_u8 = np.clip(np.round(gray_f), 0, 255).astype(np.uint8)

    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    probs = hist / max(1.0, float(gray_u8.size))
    nz = probs[probs > 0.0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    contrast = float(np.std(gray_u8))

    norm_gray = gray_f / 255.0
    gx = sobel(norm_gray, axis=0)
    gy = sobel(norm_gray, axis=1)
    edge = float(np.mean(np.hypot(gx, gy)))
    return entropy, contrast, edge


def collect_image_paths(root: str | Path, max_images: Optional[int] = None) -> List[Path]:
    """Collect image paths deterministically under `root`."""
    base = Path(root)
    if not base.is_dir():
        raise OptimizationError(f"Optimization image directory not found: {base}")
    paths = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise OptimizationError(f"No valid images found under {base}")
    if max_images is not None and max_images > 0:
        paths = paths[:max_images]
    return paths


class ImageEnhancementObjective:
    """Cached multi-image quality gain objective for metaheuristic enhancement HPO."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        weights: FitnessWeights = FitnessWeights(),
        seed: int = 42,
        eval_max_side: int = 128,
    ) -> None:
        self.weights = weights
        self.seed = seed
        self.image_paths = [Path(p) for p in image_paths]
        if not self.image_paths:
            raise OptimizationError("ImageEnhancementObjective requires at least one image path")

        self._arrays: List[np.ndarray] = []
        self._orig_metrics: List[Tuple[float, float, float]] = []
        for path in self.image_paths:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                if eval_max_side > 0 and max(rgb.size) > eval_max_side:
                    rgb.thumbnail((eval_max_side, eval_max_side))
                arr = np.asarray(rgb, dtype=np.uint8)
            self._arrays.append(arr)
            self._orig_metrics.append(compute_image_quality_metrics(arr))
        self._orig_np = np.asarray(self._orig_metrics, dtype=np.float64)
        self.eval_count = 0

    @classmethod
    def from_directory(
        cls,
        data_dir: str | Path,
        max_images: Optional[int] = None,
        weights: FitnessWeights = FitnessWeights(),
        seed: int = 42,
        eval_max_side: int = 128,
    ) -> "ImageEnhancementObjective":
        paths = collect_image_paths(data_dir, max_images=max_images)
        return cls(paths, weights=weights, seed=seed, eval_max_side=eval_max_side)

    def evaluate_params(self, params: EnhancementParams) -> Tuple[float, Dict[str, Any]]:
        """Evaluate decoded parameters across all loaded images and return fitness + breakdown."""
        enh_metrics = np.zeros_like(self._orig_np)
        for idx, arr in enumerate(self._arrays):
            enh = enhance_image_array(arr, params, seed=self.seed + idx)
            enh_metrics[idx] = compute_image_quality_metrics(enh)

        rel_gain = (enh_metrics - self._orig_np) / (self._orig_np + 1e-9)
        per_image_scores = rel_gain.dot(self.weights.as_array())
        fitness = float(np.mean(per_image_scores))
        self.eval_count += 1
        details = {
            "num_images": len(self._arrays),
            "weights": asdict(self.weights),
            "mean_orig_metrics": {
                "entropy": float(np.mean(self._orig_np[:, 0])),
                "contrast": float(np.mean(self._orig_np[:, 1])),
                "edge": float(np.mean(self._orig_np[:, 2])),
            },
            "mean_enhanced_metrics": {
                "entropy": float(np.mean(enh_metrics[:, 0])),
                "contrast": float(np.mean(enh_metrics[:, 1])),
                "edge": float(np.mean(enh_metrics[:, 2])),
            },
            "mean_relative_gains": {
                "entropy": float(np.mean(rel_gain[:, 0])),
                "contrast": float(np.mean(rel_gain[:, 1])),
                "edge": float(np.mean(rel_gain[:, 2])),
            },
        }
        return fitness, details

    def evaluate(self, vector: Sequence[float]) -> float:
        """Evaluate a `[0, 1]^11` candidate vector."""
        params = decode_vector(vector)
        fitness, _ = self.evaluate_params(params)
        return fitness
