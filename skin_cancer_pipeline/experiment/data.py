"""Centralized dataset validation, stratified splitting, and PyTorch DataLoader builders."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from skin_cancer_pipeline.exceptions import DatasetValidationError
from skin_cancer_pipeline.experiment.config import AugmentationConfig, DatasetConfig
from skin_cancer_pipeline.inference.preprocess import PreprocessConfig, preprocess_pil_to_chw
from skin_cancer_pipeline.logging_utils import get_logger


LOGGER = get_logger(__name__)
VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class DatasetSummary:
    """Validated class schema and per-split distribution metadata."""

    classes: List[str]
    class_to_idx: Dict[str, int]
    split_counts: Dict[str, Dict[str, int]]
    total_images: int


def scan_class_folder(root: Path, verify_images: bool = True) -> Tuple[List[str], List[Tuple[Path, int]]]:
    """Scan `<root>/<class>/image` layout deterministically and validate image files."""
    if not root.is_dir():
        raise DatasetValidationError(f"Dataset directory does not exist: {root}")
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise DatasetValidationError(
            f"Expected at least 2 class subdirectories under {root}, found {len(classes)}: {classes}"
        )

    samples: List[Tuple[Path, int]] = []
    for label_idx, class_name in enumerate(classes):
        class_dir = root / class_name
        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
        )
        if not files:
            raise DatasetValidationError(f"Class folder '{class_name}' under {root} contains no valid images")
        for img_path in files:
            if verify_images:
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                except Exception as exc:
                    raise DatasetValidationError(f"Corrupt or unreadable image '{img_path}': {exc}") from exc
            samples.append((img_path, label_idx))
    return classes, samples


def stratified_split_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    verify_images: bool = True,
) -> DatasetSummary:
    """Split a `<source_dir>/<class>/` dataset deterministically into `train/`, `val/`, and optional `test/`."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise DatasetValidationError(f"Split ratios must sum to 1.0 (got {total_ratio:.4f})")
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio < 0:
        raise DatasetValidationError("train_ratio and val_ratio must be > 0 and test_ratio >= 0")

    src_root = Path(source_dir)
    out_root = Path(output_dir)
    classes, _ = scan_class_folder(src_root, verify_images=verify_images)

    rng = random.Random(seed)
    split_names = ["train", "val"] + (["test"] if test_ratio > 0 else [])
    for split_name in split_names:
        (out_root / split_name).mkdir(parents=True, exist_ok=True)

    split_counts: Dict[str, Dict[str, int]] = {s: {} for s in split_names}
    total_images = 0

    for class_name in classes:
        files = sorted(
            p for p in (src_root / class_name).iterdir()
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
        )
        rng.shuffle(files)
        n = len(files)
        if n < len(split_names):
            raise DatasetValidationError(
                f"Class '{class_name}' has only {n} images, fewer than {len(split_names)} required splits."
            )

        train_end = max(1, int(n * train_ratio))
        if test_ratio > 0:
            val_end = min(n - 1, train_end + max(1, int(n * val_ratio)))
            if val_end <= train_end:
                train_end = max(1, val_end - 1)
            buckets = {
                "train": files[:train_end],
                "val": files[train_end:val_end],
                "test": files[val_end:],
            }
        else:
            train_end = min(n - 1, train_end)
            buckets = {
                "train": files[:train_end],
                "val": files[train_end:],
            }

        for split_name, bucket_files in buckets.items():
            dest_dir = out_root / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_file in bucket_files:
                shutil.copy2(src_file, dest_dir / src_file.name)
            split_counts[split_name][class_name] = len(bucket_files)
        total_images += n

    summary = DatasetSummary(
        classes=classes,
        class_to_idx={name: idx for idx, name in enumerate(classes)},
        split_counts=split_counts,
        total_images=total_images,
    )
    LOGGER.info(
        "Created stratified split at %s (%d classes, %d total images, seed=%d)",
        out_root,
        len(classes),
        total_images,
        seed,
    )
    return summary


class SkinLesionDataset(Dataset):
    """PyTorch Dataset backed by explicit `(image_path, label)` pairs and deterministic evaluation preprocessing."""

    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        preprocess_cfg: PreprocessConfig,
        train_augmentor: Optional[transforms.Compose] = None,
        enhancement_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
    ) -> None:
        self.samples = list(samples)
        self.preprocess_cfg = preprocess_cfg
        self.train_augmentor = train_augmentor
        self.enhancement_fn = enhancement_fn

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as raw_img:
            image = raw_img.convert("RGB")
        if self.enhancement_fn is not None:
            image = self.enhancement_fn(image)
        if self.train_augmentor is not None:
            image = self.train_augmentor(image)
        tensor = preprocess_pil_to_chw(image, self.preprocess_cfg)
        return tensor, label


def build_train_augmentor(cfg: AugmentationConfig) -> transforms.Compose:
    """Build training-only PIL augmentations matching repository conventions."""
    ops: List[object] = []
    if cfg.horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if cfg.vertical_flip:
        ops.append(transforms.RandomVerticalFlip(p=0.5))
    if cfg.rotation_degrees > 0:
        ops.append(transforms.RandomRotation(degrees=cfg.rotation_degrees))
    if cfg.color_jitter > 0:
        ops.append(
            transforms.ColorJitter(
                brightness=cfg.color_jitter,
                contrast=cfg.color_jitter,
                saturation=cfg.color_jitter,
            )
        )
    return transforms.Compose(ops)


def build_optional_enhancement_fn(
    params_path: Optional[str],
) -> Optional[Callable[[Image.Image], Image.Image]]:
    """Optionally construct deterministic HPO image enhancement hook from a saved JSON file."""
    if not params_path:
        return None
    src = Path(params_path)
    if not src.is_file():
        raise DatasetValidationError(f"Enhancement params JSON not found: {src}")
    raw = json.loads(src.read_text(encoding="utf-8"))
    best_params = raw.get("best_params", raw)
    # Lazy import keeps experiment/data decoupled unless optimization enhancement is enabled.
    from skin_cancer_pipeline.optimization.enhancement import EnhancementParams, apply_enhancement_pil

    params = EnhancementParams.from_dict(best_params)
    return lambda pil_img: apply_enhancement_pil(pil_img, params, seed=42)


def prepare_dataloaders(
    ds_cfg: DatasetConfig,
    preprocess_cfg: PreprocessConfig,
    aug_cfg: AugmentationConfig,
    seed: int = 42,
    working_split_dir: Optional[str | Path] = None,
) -> Tuple[DatasetSummary, Dict[str, DataLoader], Optional[torch.Tensor]]:
    """Validate dataset folders, auto-split unsplit roots cleanly, and construct DataLoaders."""
    root = Path(ds_cfg.root_dir)
    if ds_cfg.train_dir and ds_cfg.val_dir:
        split_dirs: Dict[str, Path] = {"train": Path(ds_cfg.train_dir), "val": Path(ds_cfg.val_dir)}
        if ds_cfg.test_dir:
            split_dirs["test"] = Path(ds_cfg.test_dir)
    elif (root / "train").is_dir() and (root / "val").is_dir():
        split_dirs = {"train": root / "train", "val": root / "val"}
        if (root / "test").is_dir():
            split_dirs["test"] = root / "test"
    else:
        if working_split_dir is None:
            raise DatasetValidationError(
                f"Dataset root '{root}' has no train/val folders and no working_split_dir was provided."
            )
        split_target = Path(working_split_dir)
        stratified_split_directory(
            source_dir=root,
            output_dir=split_target,
            train_ratio=ds_cfg.train_ratio,
            val_ratio=ds_cfg.val_ratio,
            test_ratio=ds_cfg.test_ratio,
            seed=seed,
            verify_images=True,
        )
        split_dirs = {"train": split_target / "train", "val": split_target / "val"}
        if (split_target / "test").is_dir():
            split_dirs["test"] = split_target / "test"

    split_samples: Dict[str, List[Tuple[Path, int]]] = {}
    ref_classes: Optional[List[str]] = None
    split_counts: Dict[str, Dict[str, int]] = {}
    total_images = 0

    for split_name, path in split_dirs.items():
        classes, samples = scan_class_folder(path, verify_images=True)
        if ref_classes is None:
            ref_classes = classes
        elif classes != ref_classes:
            raise DatasetValidationError(
                f"Class mismatch in split '{split_name}': expected {ref_classes}, got {classes}"
            )
        split_samples[split_name] = samples
        counts = Counter(lbl for _, lbl in samples)
        split_counts[split_name] = {ref_classes[i]: counts.get(i, 0) for i in range(len(ref_classes))}
        total_images += len(samples)

    assert ref_classes is not None
    summary = DatasetSummary(
        classes=ref_classes,
        class_to_idx={c: i for i, c in enumerate(ref_classes)},
        split_counts=split_counts,
        total_images=total_images,
    )

    enhancement_fn = build_optional_enhancement_fn(aug_cfg.enhancement_params_path)
    train_augmentor = build_train_augmentor(aug_cfg)

    train_dataset = SkinLesionDataset(
        split_samples["train"],
        preprocess_cfg=preprocess_cfg,
        train_augmentor=train_augmentor,
        enhancement_fn=enhancement_fn,
    )
    y_train = np.array([lbl for _, lbl in split_samples["train"]], dtype=np.int64)

    class_weights_tensor: Optional[torch.Tensor] = None
    if ds_cfg.use_class_weights and len(set(y_train.tolist())) == len(ref_classes):
        weights_np = compute_class_weight(
            class_weight="balanced",
            classes=np.arange(len(ref_classes)),
            y=y_train,
        )
        class_weights_tensor = torch.tensor(weights_np, dtype=torch.float32)

    generator = torch.Generator()
    generator.manual_seed(seed)

    if ds_cfg.weighted_sampling:
        counts = Counter(y_train.tolist())
        sample_weights = [1.0 / max(1, counts[lbl]) for lbl in y_train.tolist()]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True, generator=generator)
        train_loader = DataLoader(
            train_dataset,
            batch_size=ds_cfg.batch_size,
            sampler=sampler,
            num_workers=ds_cfg.num_workers,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=ds_cfg.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=ds_cfg.num_workers,
        )

    loaders: Dict[str, DataLoader] = {"train": train_loader}
    for eval_split in ("val", "test"):
        if eval_split in split_samples:
            eval_dataset = SkinLesionDataset(
                split_samples[eval_split],
                preprocess_cfg=preprocess_cfg,
                train_augmentor=None,  # Strictly deterministic preprocessing on val/test
                enhancement_fn=enhancement_fn,
            )
            loaders[eval_split] = DataLoader(
                eval_dataset,
                batch_size=ds_cfg.batch_size,
                shuffle=False,
                num_workers=ds_cfg.num_workers,
            )

    return summary, loaders, class_weights_tensor
