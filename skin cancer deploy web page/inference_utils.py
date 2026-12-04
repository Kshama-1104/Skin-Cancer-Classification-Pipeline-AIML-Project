"""Shared safe loading, SHA-256 verification, and preprocessing helpers for deployment & evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from typing import Dict, List, Mapping, Optional, Tuple

from PIL import Image
import torch


DEFAULT_IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
VALID_PREPROCESS_MODES = ("resize_crop", "direct_resize")
VALID_NORMALIZE_MODES = ("imagenet", "unit")


@dataclass(frozen=True)
class PreprocessConfig:
    """Image preprocessing configuration matching PyTorch training/validation pipelines."""

    image_size: int = 224
    resize_size: int = 256
    mode: str = "resize_crop"
    normalize_mode: str = "imagenet"
    mean: Tuple[float, float, float] = DEFAULT_IMAGENET_MEAN
    std: Tuple[float, float, float] = DEFAULT_IMAGENET_STD


def _parse_float_triple(raw: Optional[str], default: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if not raw:
        return default
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated floats, got: {raw!r}")
    return (parts[0], parts[1], parts[2])


def resolve_preprocess_config(
    default_image_size: int = 224,
    default_mode: str = "resize_crop",
    default_normalize_mode: str = "imagenet",
) -> PreprocessConfig:
    """Resolve preprocessing settings from environment variables.

    Defaults (`resize_crop` with `RESIZE_SIZE=round(IMAGE_SIZE * 256 / 224)`,
    `CenterCrop(IMAGE_SIZE)`, and ImageNet mean/std normalization) match the PyTorch
    validation pipelines across `VIT/`, `CBAM and other/`, and `37k dataset train models/`.
    """
    image_size = int(os.environ.get("IMAGE_SIZE", default_image_size))
    default_resize = int(round(image_size * 256 / 224))
    resize_size = int(os.environ.get("RESIZE_SIZE", default_resize))

    mode = os.environ.get("PREPROCESS_MODE", default_mode).strip().lower()
    if mode not in VALID_PREPROCESS_MODES:
        raise ValueError(f"Unsupported PREPROCESS_MODE={mode!r}; expected one of {VALID_PREPROCESS_MODES}")

    normalize_mode = os.environ.get("NORMALIZE_MODE", default_normalize_mode).strip().lower()
    if normalize_mode not in VALID_NORMALIZE_MODES:
        raise ValueError(
            f"Unsupported NORMALIZE_MODE={normalize_mode!r}; expected one of {VALID_NORMALIZE_MODES}"
        )

    mean = _parse_float_triple(os.environ.get("MEAN"), DEFAULT_IMAGENET_MEAN)
    std = _parse_float_triple(os.environ.get("STD"), DEFAULT_IMAGENET_STD)
    return PreprocessConfig(
        image_size=image_size,
        resize_size=resize_size,
        mode=mode,
        normalize_mode=normalize_mode,
        mean=mean,
        std=std,
    )


def _resize_shorter_edge_and_center_crop(
    image: Image.Image,
    resize_size: int,
    crop_size: int,
) -> Image.Image:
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


def preprocess_pil_image(image: Image.Image, cfg: PreprocessConfig) -> torch.Tensor:
    """Convert a PIL image into an NCHW float32 tensor without numpy or ByteStorage."""
    rgb = image.convert("RGB")
    bilinear = getattr(Image, "Resampling", Image).BILINEAR
    if cfg.mode == "resize_crop":
        prepared = _resize_shorter_edge_and_center_crop(rgb, cfg.resize_size, cfg.image_size)
    else:
        prepared = rgb.resize((cfg.image_size, cfg.image_size), resample=bilinear)

    byte_tensor = torch.frombuffer(bytearray(prepared.tobytes()), dtype=torch.uint8)
    tensor = byte_tensor.float().div(255.0)
    tensor = tensor.view(cfg.image_size, cfg.image_size, 3).permute(2, 0, 1)

    if cfg.normalize_mode == "imagenet":
        mean = torch.tensor(cfg.mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(cfg.std, dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std

    return tensor.unsqueeze(0)


def compute_file_sha256(file_path: str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_file_sha256(file_path: str, expected_sha256: Optional[str]) -> str:
    """Compute SHA-256 digest and raise ValueError if expected_sha256 does not match."""
    actual = compute_file_sha256(file_path)
    if expected_sha256:
        normalized = expected_sha256.strip().lower()
        if actual != normalized:
            raise ValueError(
                f"SHA-256 verification failed for {file_path}: expected {normalized}, got {actual}"
            )
    return actual


def safe_load_checkpoint(
    model_path: str,
    device: torch.device | str = "cpu",
    expected_sha256: Optional[str] = None,
) -> object:
    """Verify optional SHA-256 and load a PyTorch checkpoint strictly with weights_only=True.

    Never falls back to unrestricted pickle deserialization (`weights_only=False`).
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if expected_sha256:
        verify_file_sha256(model_path, expected_sha256)
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "Safe checkpoint loading requires PyTorch >= 2.1.0 with `weights_only=True` support; "
            "unrestricted pickle deserialization fallback is disabled."
        ) from exc


def extract_state_dict(obj: object) -> Dict[str, torch.Tensor]:
    """Extract and clean a `state_dict` mapping (`module.` prefixes stripped)."""
    if not isinstance(obj, Mapping):
        raise RuntimeError(
            "Checkpoint is not a state_dict mapping. Safe loading forbids raw pickled nn.Module "
            "objects; export a TorchScript archive via export_to_torchscript.py instead."
        )
    candidate: object = obj
    for key in ("model_state_dict", "state_dict"):
        if key in obj and isinstance(obj[key], Mapping):
            candidate = obj[key]
            break
    if not isinstance(candidate, Mapping):
        raise RuntimeError("Invalid state_dict container structure.")
    return {
        (k[len("module."):] if isinstance(k, str) and k.startswith("module.") else k): v
        for k, v in candidate.items()
    }


def load_timm_classifier(
    model_path: str,
    num_classes: int,
    device: torch.device,
    model_name: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    strict: Optional[bool] = None,
):
    """Instantiate a `timm` classifier and safely load weights_only state_dict parameters."""
    import timm

    arch = (model_name or os.environ.get("MODEL_NAME", "vit_base_patch16_224")).strip()
    strict_load = (
        strict
        if strict is not None
        else os.environ.get("STRICT_LOAD", "true").strip().lower() == "true"
    )
    raw = safe_load_checkpoint(model_path, map_device := device, expected_sha256=expected_sha256)
    del map_device
    state_dict = extract_state_dict(raw)
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    model.load_state_dict(state_dict, strict=strict_load)
    model.to(device)
    model.eval()
    return model, arch


def resolve_server_bind(default_port: int = 5000) -> Tuple[str, int, bool]:
    """Read safe loopback-by-default Flask binding configuration from env vars."""
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", default_port))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    return host, port, debug


def validate_image_extension(filename: Optional[str], allowed_extensions: Tuple[str, ...]) -> Optional[str]:
    """Validate uploaded image filename and return lowercased extension or None."""
    if not filename or "." not in filename:
        return None
    ext = filename.rsplit(".", 1)[1].lower()
    return ext if ext in allowed_extensions else None


def is_valid_skin_image(
    image: Image.Image,
    min_size: int = 50,
    min_unique_colors: int = 6,
    downsample_for_check: bool = True,
) -> bool:
    """Perform basic non-empty dimension and color-variance sanity checks on lesion images."""
    try:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        width, height = rgb.size
        if width < min_size or height < min_size:
            return False
        sample = rgb.resize((32, 32)) if downsample_for_check else rgb
        pixels = list(sample.getdata())
        check_slice = pixels if downsample_for_check else pixels[:100]
        return len(set(check_slice)) >= min_unique_colors
    except Exception:
        return False


def load_labels(labels_path: Optional[str] = None) -> List[str]:
    """Load class label list from JSON file when present."""
    import json

    path = labels_path or os.environ.get("LABELS_PATH", "labels.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, list) and all(isinstance(x, str) for x in data):
                return data
        except Exception:
            pass
    return []
