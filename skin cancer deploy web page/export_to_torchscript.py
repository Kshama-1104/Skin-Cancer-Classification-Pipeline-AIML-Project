"""
Export a PyTorch model checkpoint (state_dict) to TorchScript for deployment.

Option A: Use built-in presets for common torchvision models (no code edits).
Option B: Implement build_model() yourself to match your custom architecture.

Usage (PowerShell):
  .\.venv\Scripts\Activate.ps1
  python export_to_torchscript.py --checkpoint ../VIT/vit-87.88%/final_vit_pytorch.pt --out model_scripted.pt --image-size 224 --num-classes 2 --preset mobilenet_v3_large_256
"""

import argparse
import os
import sys

import torch
import torchvision.models as models

from inference_utils import extract_state_dict, safe_load_checkpoint


def build_model(num_classes: int) -> torch.nn.Module:
    """Customize this if you didn't use a preset."""
    raise NotImplementedError("Provide a model or use --preset.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export PyTorch state_dict checkpoint safely to TorchScript.")
    parser.add_argument("--checkpoint", required=True, help="Path to state_dict .pt checkpoint")
    parser.add_argument("--out", default="model_scripted.pt", help="Output TorchScript file path")
    parser.add_argument("--num-classes", type=int, default=1000, help="Number of output classes")
    parser.add_argument("--image-size", type=int, default=224, help="Square input size (H=W)")
    parser.add_argument("--sha256", default=None, help="Optional expected SHA-256 hex digest of checkpoint")
    parser.add_argument(
        "--preset",
        choices=[
            "resnet18", "resnet34", "resnet50",
            "mobilenet_v3_small", "mobilenet_v3_large", "mobilenet_v3_large_256",
            "efficientnet_b0", "efficientnet_b1",
            "vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32",
        ],
        help=(
            "Build a matching torchvision backbone automatically "
            "(use mobilenet_v3_large_256 for VIT/vit-87.88%/final_vit_pytorch.pt)"
        ),
    )
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1

    if args.preset:
        if args.preset.startswith("resnet"):
            backbone = getattr(models, args.preset)(weights=None)
            backbone.fc = torch.nn.Linear(backbone.fc.in_features, args.num_classes)
            model = backbone
        elif args.preset == "mobilenet_v3_large_256":
            # Exact classifier head from VIT/vit-87.88%/vit.ipynb (final_vit_pytorch.pt)
            backbone = models.mobilenet_v3_large(weights=None)
            in_features = backbone.classifier[0].in_features
            backbone.classifier = torch.nn.Sequential(
                torch.nn.Linear(in_features, 256),
                torch.nn.Hardswish(),
                torch.nn.Dropout(p=0.2),
                torch.nn.Linear(256, args.num_classes),
            )
            model = backbone
        elif args.preset.startswith("mobilenet_v3"):
            backbone = getattr(models, args.preset)(weights=None)
            in_features = backbone.classifier[-1].in_features
            backbone.classifier[-1] = torch.nn.Linear(in_features, args.num_classes)
            model = backbone
        elif args.preset.startswith("efficientnet_b"):
            backbone = getattr(models, args.preset)(weights=None)
            in_features = backbone.classifier[1].in_features
            backbone.classifier[1] = torch.nn.Linear(in_features, args.num_classes)
            model = backbone
        elif args.preset.startswith("vit_"):
            backbone = getattr(models, args.preset)(weights=None)
            if hasattr(backbone, "heads") and hasattr(backbone.heads, "head"):
                in_features = backbone.heads.head.in_features
                backbone.heads.head = torch.nn.Linear(in_features, args.num_classes)
            else:
                in_features = backbone.classifier.in_features  # type: ignore[attr-defined]
                backbone.classifier = torch.nn.Linear(in_features, args.num_classes)  # type: ignore[attr-defined]
            model = backbone
        else:
            raise ValueError(f"Unsupported preset: {args.preset}")
    else:
        model = build_model(num_classes=args.num_classes)

    raw_state = safe_load_checkpoint(args.checkpoint, device="cpu", expected_sha256=args.sha256)
    state_dict = extract_state_dict(raw_state)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    example_input = torch.randn(1, 3, args.image_size, args.image_size)
    with torch.no_grad():
        traced = torch.jit.trace(model, example_input)
        traced.save(args.out)

    print(f"Exported TorchScript model to: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
