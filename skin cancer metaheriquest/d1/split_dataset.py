"""Stratified dataset splitter for dermatological lesion classification.

Supports both 2-way (train/val) and 3-way (train/val/test) class-preserving splits
via CLI flags, while defaulting to interactive 80/20 splitting of `a1` when run
without arguments.
"""

import argparse
import os
import random
import shutil
import sys
from pathlib import Path


def split_dataset(
    source_dir: str,
    output_dir: str = ".",
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    random_seed: int = 42,
) -> None:
    """Split dataset into class-stratified train, val, and optional test directories."""
    random.seed(random_seed)

    source_path = Path(source_dir)
    out_root = Path(output_dir)

    splits = ["train", "val"] + (["test"] if test_ratio > 0 else [])
    for split_name in splits:
        (out_root / split_name).mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([d for d in source_path.iterdir() if d.is_dir()])
    print(f"Found {len(class_dirs)} classes:")
    for class_dir in class_dirs:
        print(f"  - {class_dir.name}")

    summary_msg = f"train={train_ratio*100:.0f}%, val={val_ratio*100:.0f}%"
    if test_ratio > 0:
        summary_msg += f", test={test_ratio*100:.0f}%"
    print(f"\nSplitting ({summary_msg}) into '{out_root.resolve()}'...")

    for class_dir in class_dirs:
        class_name = class_dir.name
        image_files = sorted(
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
        if not image_files:
            print(f"  [skip] No image files found in {class_name}")
            continue

        random.shuffle(image_files)
        total = len(image_files)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio) if test_ratio > 0 else total

        split_map = {
            "train": image_files[:train_end],
            "val": image_files[train_end:val_end],
        }
        if test_ratio > 0:
            split_map["test"] = image_files[val_end:]

        for split_name, files in split_map.items():
            dest_dir = out_root / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for file_path in files:
                shutil.copy2(file_path, dest_dir / file_path.name)

        counts_str = ", ".join(f"{k}={len(v)}" for k, v in split_map.items())
        print(f"  {class_name}: {total} total ({counts_str})")

    print("\nDataset split completed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split class-organized dermatological images into stratified train/val(/test) folders."
    )
    parser.add_argument("--source-dir", default="a1", help="Source directory containing <class>/ subfolders (default: a1)")
    parser.add_argument("--output-dir", default=".", help="Output root where train/, val/, and optional test/ are written")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Training split fraction (default: 0.8)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split fraction (default: 0.2)")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="Optional held-out test split fraction (default: 0.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible shuffling (default: 42)")
    parser.add_argument("-y", "--yes", action="store_true", help="Proceed non-interactively without confirmation prompt")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        print(f"Error: Split ratios must sum to 1.0 (got {total_ratio:.4f})")
        return 1

    if not os.path.isdir(args.source_dir):
        print(f"Error: Source directory '{args.source_dir}' not found.")
        return 1

    print("=" * 60)
    print("DATASET SPLIT TOOL")
    print("=" * 60)
    print(f"Source directory: {args.source_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Ratios (train/val/test): {args.train_ratio:.2f} / {args.val_ratio:.2f} / {args.test_ratio:.2f}")
    print(f"Random seed: {args.seed}")
    print("=" * 60)

    if not args.yes and len(sys.argv) == 1:
        response = input("\nDo you want to proceed with the split? (y/n): ").lower().strip()
        if response != "y":
            print("Operation cancelled.")
            return 0

    split_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
