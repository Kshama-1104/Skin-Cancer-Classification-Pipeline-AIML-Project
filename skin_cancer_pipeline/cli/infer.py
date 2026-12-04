"""CLI entrypoint for model inspection, SHA-256 verification, CLI prediction, and Flask API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from skin_cancer_pipeline.inference.api import create_app
from skin_cancer_pipeline.inference.predictor import InferenceService
from skin_cancer_pipeline.inference.registry import ModelRegistry, ModelSpec
from skin_cancer_pipeline.logging_utils import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scc-infer",
        description="Verified model management, CLI prediction, and REST inference server.",
    )
    parser.add_argument("--registry", default="models/registry.json", help="Path to model registry JSON")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-models", help="List registered models and verify availability.")
    p_list.add_argument("--verify-sha256", action="store_true")

    p_verify = sub.add_parser("verify", help="Verify SHA-256 and actually load a registered model.")
    p_verify.add_argument("--model-id", default=None)

    p_pred = sub.add_parser("predict", help="Run deterministic prediction on a single image.")
    p_pred.add_argument("--image", required=True)
    p_pred.add_argument("--model-id", default=None)
    p_pred.add_argument("--checkpoint", default=None, help="Optional ad-hoc PyTorch checkpoint path")
    p_pred.add_argument("--arch", default="mobilenet_v3_large_256")
    p_pred.add_argument("--labels", default="benign,malignant")
    p_pred.add_argument("--sha256", default=None)

    p_serve = sub.add_parser("serve", help="Start local Flask inference server (127.0.0.1 by default).")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    if args.command == "list-models":
        reg = ModelRegistry.load(args.registry)
        entries = [reg.check_availability(m.model_id, verify_hash=args.verify_sha256) for m in reg.list_models()]
        print(json.dumps({"default_model_id": reg.default_model_id, "models": entries}, indent=2))
        return 0

    if args.command == "verify":
        reg = ModelRegistry.load(args.registry)
        service = InferenceService(reg, verify_sha256=True)
        readiness = service.check_readiness(model_id=args.model_id)
        print(json.dumps(readiness, indent=2))
        return 0 if readiness.get("ready") else 1

    if args.command == "predict":
        if args.checkpoint:
            labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()]
            reg = ModelRegistry(repo_root=Path.cwd())
            reg.register(
                ModelSpec(
                    model_id="adhoc_model",
                    display_name="Ad-hoc Checkpoint",
                    version="custom",
                    architecture=args.arch,
                    backend="pytorch_state_dict",
                    num_classes=len(labels),
                    labels=labels,
                    checkpoint_path=str(Path(args.checkpoint).resolve()),
                    expected_sha256=args.sha256,
                ),
                set_default=True,
            )
            target_id = "adhoc_model"
        else:
            reg = ModelRegistry.load(args.registry)
            target_id = args.model_id
        service = InferenceService(reg, verify_sha256=True)
        result = service.predict_path(args.image, model_id=target_id)
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "serve":
        app = create_app(registry_path=args.registry)
        app.run(host=args.host, port=args.port, debug=False)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
