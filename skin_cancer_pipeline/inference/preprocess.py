"""Shared preprocessing, SHA-256 verification, and safe PyTorch loading utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import os
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from PIL import Image
import torch

from skin_cancer_pipeline.exceptions import (
    CheckpointError,
    ConfigurationError,
    SecurityVerificationError,
)


DEFAULT_IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
VALID_PREPROCESS_MODES = ("resize_crop", "direct_resize")
VALID_NORMALIZE_MODES = ("imagenet", "unit")


@dataclass(frozen=True)
class PreprocessConfig:
    """Deterministic image preprocessing specification shared across train/eval/serve."""

    image_size: int = 224
    resize_size: int = 256
    mode: str = "resize_crop"
    normalize_mode: str = "imagenet"
    mean: Tuple[float, float, float] = DEFAULT_IMAGENET_MEAN
    std: Tuple[float, float, float] = DEFAULT_IMAGENET_STD

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ConfigurationError(f"image_size must be positive, got {self.image_size}")
        if self.resize_size < self.image_size and self.mode == "resize_crop":
            raise ConfigurationError(
                f"resize_size ({self.resize_size}) must be >= image_size ({self.image_size}) for resize_crop"
            )
        if self.mode not in VALID_PREPROCESS_MODES:
            raise ConfigurationError(f"Unsupported mode={self.mode!r}; expected {VALID_PREPROCESS_MODES}")
        if self.normalize_mode not in VALID_NORMALIZE_MODES:
            raise ConfigurationError(
                f"Unsupported normalize_mode={self.normalize_mode!r}; expected {VALID_NORMALIZE_MODES}"
            )
        if len(self.mean) != 3 or len(self.std) != 3 or any(s <= 0 for s in self.std):
            raise ConfigurationError("mean and std must have length 3 and positive std values")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)


def resize_shorter_edge_and_center_crop(
    image: Image.Image,
    resize_size: int,
    crop_size: int,
) -> Image.Image:
    """Resize shorter edge to `resize_size` preserving aspect ratio, then center-crop."""
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {image.size}")
    if width < height:
        new_w = resize_size
        new_h = max(crop_size, int(round(height * (resize_size / width))))
    else:
        new_h = resize_size
        new_w = max(crop_size, int(round(width * (resize_size / height))))

    bilinear = getattr(Image, "Resampling", Image).BILINEAR
    resized = image.resize((new_w, new_h), resample=bilinear)
    left = max(0, (new_w - crop_size) // 2)
    top = max(0, (new_h - crop_size) // 2)
    return resized.crop((left, top, left + crop_size, top + crop_size))


def preprocess_pil_to_chw(image: Image.Image, cfg: PreprocessConfig) -> torch.Tensor:
    """Convert a PIL image to a deterministic CHW float32 tensor."""
    rgb = image.convert("RGB")
    bilinear = getattr(Image, "Resampling", Image).BILINEAR
    if cfg.mode == "resize_crop":
        prepared = resize_shorter_edge_and_center_crop(rgb, cfg.resize_size, cfg.image_size)
    else:
        prepared = rgb.resize((cfg.image_size, cfg.image_size), resample=bilinear)

    byte_tensor = torch.frombuffer(bytearray(prepared.tobytes()), dtype=torch.uint8)
    tensor = byte_tensor.float().div(255.0)
    tensor = tensor.view(cfg.image_size, cfg.image_size, 3).permute(2, 0, 1)

    if cfg.normalize_mode == "imagenet":
        mean = torch.tensor(cfg.mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(cfg.std, dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std

    return tensor


def preprocess_pil_image(image: Image.Image, cfg: PreprocessConfig) -> torch.Tensor:
    """Convert a PIL image into an NCHW (1, C, H, W) float32 tensor."""
    return preprocess_pil_to_chw(image, cfg).unsqueeze(0)


def compute_file_sha256(file_path: str | os.PathLike[str]) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    path_str = os.fspath(file_path)
    if not os.path.isfile(path_str):
        raise CheckpointError(f"File not found for SHA-256 calculation: {path_str}")
    digest = hashlib.sha256()
    with open(path_str, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_file_sha256(file_path: str | os.PathLike[str], expected_sha256: Optional[str]) -> str:
    """Verify file SHA-256 digest when provided; raises SecurityVerificationError on mismatch."""
    actual = compute_file_sha256(file_path)
    if expected_sha256:
        normalized = expected_sha256.strip().lower()
        if actual != normalized:
            raise SecurityVerificationError(
                f"SHA-256 verification failed for {file_path}: expected {normalized}, got {actual}"
            )
    return actual


def safe_load_checkpoint(
    model_path: str | os.PathLike[str],
    device: torch.device | str = "cpu",
    expected_sha256: Optional[str] = None,
) -> object:
    """Verify optional SHA-256 and load a PyTorch checkpoint strictly with weights_only=True."""
    path_str = os.fspath(model_path)
    if not os.path.exists(path_str):
        raise CheckpointError(f"Model file not found: {path_str}")
    if expected_sha256:
        verify_file_sha256(path_str, expected_sha256)
    try:
        return torch.load(path_str, map_location=device, weights_only=True)
    except TypeError as exc:
        raise SecurityVerificationError(
            "Safe checkpoint loading requires PyTorch >= 2.1.0 with `weights_only=True`; "
            "unrestricted pickle fallback is disabled."
        ) from exc
    except Exception as exc:
        raise CheckpointError(f"Failed safe weights_only load for {path_str}: {exc}") from exc


def extract_state_dict(
    raw_checkpoint: object,
    prefixes: Iterable[str] = ("module.", "model."),
) -> Dict[str, torch.Tensor]:
    """Extract a clean tensor state_dict from a mapping or nested state_dict wrapper."""
    if not isinstance(raw_checkpoint, Mapping):
        raise CheckpointError(
            "Checkpoint must be a serialized state_dict mapping; pickled nn.Module objects are not permitted."
        )
    candidate: object = raw_checkpoint
    for key in ("state_dict", "model_state_dict", "model", "net"):
        nested = raw_checkpoint.get(key) if isinstance(raw_checkpoint, Mapping) else None
        if isinstance(nested, Mapping):
            candidate = nested
            break
    if not isinstance(candidate, Mapping):
        raise CheckpointError("Could not extract tensor mapping from checkpoint")

    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in candidate.items():
        if not isinstance(value, torch.Tensor):
            continue
        new_key = str(key)
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    if not cleaned:
        raise CheckpointError("Checkpoint mapping contains zero tensor parameters")
    return cleaned
