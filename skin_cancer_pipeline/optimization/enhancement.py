"""Deterministic 11-parameter dermatological image enhancement pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import gaussian_filter

from skin_cancer_pipeline.exceptions import OptimizationError


NUM_ENHANCEMENT_DIMS = 11
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

PARAM_SPECS: List[Dict[str, Any]] = [
    {"name": "clahe_prob", "index": 0, "range": (0.0, 1.0)},
    {"name": "clahe_clip", "index": 1, "range": (1.0, 8.0)},
    {"name": "clahe_tile", "index": 2, "choices": [(8, 8), (16, 16), (32, 32)]},
    {"name": "brightness", "index": 3, "range": (0.5, 1.7)},
    {"name": "contrast", "index": 4, "range": (0.5, 1.7)},
    {"name": "saturation", "index": 5, "range": (0.5, 1.7)},
    {"name": "hue", "index": 6, "range": (-0.2, 0.2)},
    {"name": "blur_sigma", "index": 7, "range": (0.0, 3.0)},
    {"name": "sharpen", "index": 8, "range": (0.0, 2.0)},
    {"name": "noise_std", "index": 9, "range": (0.0, 0.05)},
    {"name": "unsharp_prob", "index": 10, "range": (0.0, 1.0)},
]


@dataclass(frozen=True)
class EnhancementParams:
    """Decoded 11-parameter configuration matching the repository's HPO formulation."""

    clahe_prob: float = 0.5
    clahe_clip: float = 2.5
    clahe_tile: Tuple[int, int] = (8, 8)
    brightness: float = 1.05
    contrast: float = 1.15
    saturation: float = 1.0
    hue: float = 0.0
    blur_sigma: float = 0.2
    sharpen: float = 0.6
    noise_std: float = 0.0
    unsharp_prob: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["clahe_tile"] = list(self.clahe_tile)
        return payload

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "EnhancementParams":
        tile = raw.get("clahe_tile", (8, 8))
        if isinstance(tile, list):
            tile = (int(tile[0]), int(tile[1]))
        return cls(
            clahe_prob=float(raw.get("clahe_prob", 0.5)),
            clahe_clip=float(raw.get("clahe_clip", 2.5)),
            clahe_tile=tile,
            brightness=float(raw.get("brightness", 1.05)),
            contrast=float(raw.get("contrast", 1.15)),
            saturation=float(raw.get("saturation", 1.0)),
            hue=float(raw.get("hue", 0.0)),
            blur_sigma=float(raw.get("blur_sigma", 0.2)),
            sharpen=float(raw.get("sharpen", 0.6)),
            noise_std=float(raw.get("noise_std", 0.0)),
            unsharp_prob=float(raw.get("unsharp_prob", 0.5)),
        )


def decode_vector(vector: Iterable[float]) -> EnhancementParams:
    """Map an 11-dimensional normalized `[0, 1]` vector to `EnhancementParams`."""
    vec = np.clip(np.asarray(list(vector), dtype=np.float64), 0.0, 1.0)
    if vec.shape != (NUM_ENHANCEMENT_DIMS,):
        raise OptimizationError(f"Expected vector of length {NUM_ENHANCEMENT_DIMS}, got {vec.shape}")
    tile = (8, 8) if vec[2] < 0.33 else ((16, 16) if vec[2] < 0.66 else (32, 32))
    return EnhancementParams(
        clahe_prob=float(vec[0]),
        clahe_clip=float(1.0 + vec[1] * 7.0),
        clahe_tile=tile,
        brightness=float(0.5 + vec[3] * 1.2),
        contrast=float(0.5 + vec[4] * 1.2),
        saturation=float(0.5 + vec[5] * 1.2),
        hue=float(-0.2 + vec[6] * 0.4),
        blur_sigma=float(vec[7] * 3.0),
        sharpen=float(vec[8] * 2.0),
        noise_std=float(vec[9] * 0.05),
        unsharp_prob=float(vec[10]),
    )


def encode_params(params: EnhancementParams) -> np.ndarray:
    """Encode `EnhancementParams` back into normalized `[0, 1]^11` representation."""
    tile_val = 0.16 if params.clahe_tile[0] <= 8 else (0.50 if params.clahe_tile[0] <= 16 else 0.84)
    return np.clip(
        np.array(
            [
                params.clahe_prob,
                (params.clahe_clip - 1.0) / 7.0,
                tile_val,
                (params.brightness - 0.5) / 1.2,
                (params.contrast - 0.5) / 1.2,
                (params.saturation - 0.5) / 1.2,
                (params.hue + 0.2) / 0.4,
                params.blur_sigma / 3.0,
                params.sharpen / 2.0,
                params.noise_std / 0.05,
                params.unsharp_prob,
            ],
            dtype=np.float64,
        ),
        0.0,
        1.0,
    )


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """Vectorized uint8 RGB -> float32 HSV `[0..1]`."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g)
    mask_b = nz & (cmax == b)
    h[mask_r] = ((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0
    h[mask_g] = ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0
    h[mask_b] = ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0
    h = (h / 6.0) % 1.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return np.stack([h, s, cmax], axis=-1)


def _hsv_to_rgb_np(hsv: np.ndarray) -> np.ndarray:
    """Vectorized float32 HSV `[0..1]` -> uint8 RGB."""
    h = (hsv[..., 0] % 1.0) * 6.0
    s = np.clip(hsv[..., 1], 0.0, 1.0)
    v = np.clip(hsv[..., 2], 0.0, 1.0)
    c = v * s
    x = c * (1.0 - np.abs((h % 2.0) - 1.0))
    m = v - c

    hi = np.floor(h).astype(np.int32) % 6
    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)

    cases = [
        (c, x, np.zeros_like(v)),
        (x, c, np.zeros_like(v)),
        (np.zeros_like(v), c, x),
        (np.zeros_like(v), x, c),
        (x, np.zeros_like(v), c),
        (c, np.zeros_like(v), x),
    ]
    for code, (rc, gc, bc) in enumerate(cases):
        mask = hi == code
        r[mask] = rc[mask]
        g[mask] = gc[mask]
        b[mask] = bc[mask]

    rgb = np.stack([r + m, g + m, b + m], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0.0, 255.0).astype(np.uint8)


def apply_clahe_rgb(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply contrast-limited adaptive histogram equalization on luminance without requiring OpenCV."""
    h, w, _ = rgb.shape
    hsv = _rgb_to_hsv_np(rgb)
    val_u8 = np.clip(np.round(hsv[..., 2] * 255.0), 0, 255).astype(np.uint8)

    # Keep tile regions >= 8px where possible so small evaluation thumbnails avoid degenerate 1px tiles
    gy = max(2, min(int(tile_grid[0]), max(2, h // 8)))
    gx = max(2, min(int(tile_grid[1]), max(2, w // 8)))
    tile_h = max(1, h // gy)
    tile_w = max(1, w // gx)

    luts = np.zeros((gy, gx, 256), dtype=np.float32)
    for ty in range(gy):
        y0 = ty * tile_h
        y1 = h if ty == gy - 1 else (ty + 1) * tile_h
        for tx in range(gx):
            x0 = tx * tile_w
            x1 = w if tx == gx - 1 else (tx + 1) * tile_w
            patch = val_u8[y0:y1, x0:x1]
            hist = np.bincount(patch.ravel(), minlength=256).astype(np.float32)
            n_pix = max(1.0, float(patch.size))
            limit = max(1.0, float(clip_limit) * (n_pix / 256.0))
            excess = np.maximum(hist - limit, 0.0).sum()
            clipped = np.minimum(hist, limit) + (excess / 256.0)
            cdf = np.cumsum(clipped)
            cdf_min = cdf[cdf > 0][0] if np.any(cdf > 0) else 0.0
            denom = max(1.0, cdf[-1] - cdf_min)
            luts[ty, tx] = np.clip((cdf - cdf_min) / denom, 0.0, 1.0)

    # Bilinear interpolation between tile centers
    cy = np.array([((ty + 0.5) * h / gy) for ty in range(gy)], dtype=np.float32)
    cx = np.array([((tx + 0.5) * w / gx) for tx in range(gx)], dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)

    y_hi = np.clip(np.searchsorted(cy, ys, side="right"), 1, gy - 1)
    y_lo = y_hi - 1
    wy = np.clip((ys - cy[y_lo]) / np.maximum(cy[y_hi] - cy[y_lo], 1e-6), 0.0, 1.0)[:, None]

    x_hi = np.clip(np.searchsorted(cx, xs, side="right"), 1, gx - 1)
    x_lo = x_hi - 1
    wx = np.clip((xs - cx[x_lo]) / np.maximum(cx[x_hi] - cx[x_lo], 1e-6), 0.0, 1.0)[None, :]

    v00 = luts[y_lo[:, None], x_lo[None, :], val_u8]
    v01 = luts[y_lo[:, None], x_hi[None, :], val_u8]
    v10 = luts[y_hi[:, None], x_lo[None, :], val_u8]
    v11 = luts[y_hi[:, None], x_hi[None, :], val_u8]

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    hsv[..., 2] = np.clip(top * (1.0 - wy) + bot * wy, 0.0, 1.0)
    return _hsv_to_rgb_np(hsv)


def color_jitter_rgb(
    rgb: np.ndarray,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    hue: float = 0.0,
) -> np.ndarray:
    """Adjust brightness, contrast, saturation, and hue cleanly."""
    pil = Image.fromarray(rgb)
    if abs(brightness - 1.0) > 1e-6:
        pil = ImageEnhance.Brightness(pil).enhance(float(brightness))
    if abs(contrast - 1.0) > 1e-6:
        pil = ImageEnhance.Contrast(pil).enhance(float(contrast))
    if abs(saturation - 1.0) > 1e-6:
        pil = ImageEnhance.Color(pil).enhance(float(saturation))
    arr = np.asarray(pil, dtype=np.uint8)
    if abs(hue) > 1e-6:
        hsv = _rgb_to_hsv_np(arr)
        hsv[..., 0] = (hsv[..., 0] + float(hue)) % 1.0
        arr = _hsv_to_rgb_np(hsv)
    return arr


def gaussian_blur_rgb(rgb: np.ndarray, sigma: float) -> np.ndarray:
    """Apply isotropic spatial Gaussian smoothing per RGB channel."""
    if sigma <= 1e-6:
        return rgb
    out = gaussian_filter(rgb.astype(np.float32), sigma=(float(sigma), float(sigma), 0.0))
    return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)


def unsharp_mask_rgb(rgb: np.ndarray, amount: float = 0.5) -> np.ndarray:
    """Apply unsharp masking enhancement."""
    if amount <= 1e-6:
        return rgb
    base = rgb.astype(np.float32)
    blurred = gaussian_filter(base, sigma=(1.0, 1.0, 0.0))
    sharpened = (1.0 + float(amount)) * base - float(amount) * blurred
    return np.clip(np.round(sharpened), 0.0, 255.0).astype(np.uint8)


def add_gaussian_noise_rgb(rgb: np.ndarray, std: float, seed: int = 42) -> np.ndarray:
    """Add deterministic zero-mean Gaussian noise."""
    if std <= 1e-9:
        return rgb
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(std) * 255.0, size=rgb.shape).astype(np.float32)
    return np.clip(np.round(rgb.astype(np.float32) + noise), 0.0, 255.0).astype(np.uint8)


def enhance_image_array(rgb: np.ndarray, params: EnhancementParams, seed: int = 42) -> np.ndarray:
    """Execute the deterministic 11-parameter enhancement pipeline on a uint8 RGB array."""
    clahe_img = apply_clahe_rgb(rgb, clip_limit=params.clahe_clip, tile_grid=params.clahe_tile)
    out = np.round(
        (1.0 - params.clahe_prob) * rgb.astype(np.float32) + params.clahe_prob * clahe_img.astype(np.float32)
    ).astype(np.uint8)

    jittered = color_jitter_rgb(
        out,
        brightness=params.brightness,
        contrast=params.contrast,
        saturation=params.saturation,
        hue=params.hue,
    )
    out = np.round(0.6 * out.astype(np.float32) + 0.4 * jittered.astype(np.float32)).astype(np.uint8)

    blurred = gaussian_blur_rgb(out, sigma=params.blur_sigma)
    sharpened = unsharp_mask_rgb(blurred, amount=params.sharpen) if params.sharpen > 1e-6 else blurred
    out = np.round(
        (1.0 - params.unsharp_prob) * blurred.astype(np.float32)
        + params.unsharp_prob * sharpened.astype(np.float32)
    ).astype(np.uint8)

    if params.noise_std > 1e-9:
        out = add_gaussian_noise_rgb(out, std=params.noise_std, seed=seed)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_enhancement_pil(image: Image.Image, params: EnhancementParams, seed: int = 42) -> Image.Image:
    """Apply enhancement pipeline to a PIL Image and return an RGB PIL Image."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    enhanced = enhance_image_array(arr, params, seed=seed)
    return Image.fromarray(enhanced, mode="RGB")


def enhance_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    params: EnhancementParams,
    seed: int = 42,
) -> int:
    """Apply enhancement parameters across a directory tree preserving subfolder layout."""
    src = Path(source_dir)
    dst = Path(output_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src}")
    count = 0
    for path in sorted(src.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = path.relative_to(src)
        out_path = dst / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as img:
            enh = apply_enhancement_pil(img, params, seed=seed + count)
            enh.save(out_path)
        count += 1
    return count
