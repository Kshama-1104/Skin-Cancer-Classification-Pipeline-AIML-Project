"""Verified checkpoint loading for PyTorch state_dict and TorchScript models."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import torch
import torch.nn as nn

from skin_cancer_pipeline.exceptions import CheckpointError, ModelNotReadyError
from skin_cancer_pipeline.experiment.models import build_model
from skin_cancer_pipeline.inference.preprocess import (
    compute_file_sha256,
    extract_state_dict,
    safe_load_checkpoint,
    verify_file_sha256,
)
from skin_cancer_pipeline.inference.registry import ModelSpec


@dataclass
class LoadedModelBundle:
    """In-memory verified model ready for deterministic inference."""

    spec: ModelSpec
    module: nn.Module
    resolved_path: Path
    verified_sha256: str
    device: torch.device


def load_verified_model(
    spec: ModelSpec,
    repo_root: Path,
    device: torch.device | str = "cpu",
    verify_sha256: bool = True,
) -> LoadedModelBundle:
    """Verify file integrity and load a model strictly according to its ModelSpec."""
    spec.validate()
    resolved = spec.resolve_path(repo_root)
    if not resolved.is_file():
        raise ModelNotReadyError(f"Model '{spec.model_id}' artifact is unavailable: {resolved}")

    if spec.backend == "keras":
        if importlib.util.find_spec("tensorflow") is None:
            raise ModelNotReadyError(
                f"Model '{spec.model_id}' requires TensorFlow (>=2.16 / Keras 3), which is not installed."
            )
        raise ModelNotReadyError(
            f"Keras serving is not enabled inside the PyTorch inference loader for '{spec.model_id}'."
        )

    expected = spec.expected_sha256 if verify_sha256 else None
    actual_sha = (
        verify_file_sha256(resolved, expected)
        if expected
        else compute_file_sha256(resolved)
    )
    dev = torch.device(device)

    if spec.backend == "torchscript":
        try:
            scripted = torch.jit.load(str(resolved), map_location=dev)
            scripted.eval()
        except Exception as exc:
            raise CheckpointError(f"Failed loading TorchScript archive '{resolved}': {exc}") from exc
        _verify_output_shape(scripted, spec, dev)
        return LoadedModelBundle(
            spec=spec,
            module=scripted,
            resolved_path=resolved,
            verified_sha256=actual_sha,
            device=dev,
        )

    if spec.backend == "pytorch_state_dict":
        raw = safe_load_checkpoint(resolved, device=dev, expected_sha256=None)
        state = extract_state_dict(raw)
        model = build_model(
            architecture=spec.architecture,
            num_classes=spec.num_classes,
            pretrained=False,
            image_size=spec.preprocess.image_size,
        )
        try:
            model.load_state_dict(state, strict=True)
        except Exception as exc:
            raise CheckpointError(
                f"Architecture mismatch loading '{resolved}' into '{spec.architecture}': {exc}"
            ) from exc
        model.to(dev)
        model.eval()
        _verify_output_shape(model, spec, dev)
        return LoadedModelBundle(
            spec=spec,
            module=model,
            resolved_path=resolved,
            verified_sha256=actual_sha,
            device=dev,
        )

    raise CheckpointError(f"Unsupported backend: {spec.backend!r}")


def _verify_output_shape(module: nn.Module, spec: ModelSpec, device: torch.device) -> None:
    """Confirm forward output logits match declared spec.num_classes."""
    dummy = torch.zeros(1, 3, spec.preprocess.image_size, spec.preprocess.image_size, device=device)
    with torch.no_grad():
        out = module(dummy)
    if out.ndim != 2 or out.shape[0] != 1 or out.shape[1] != spec.num_classes:
        raise CheckpointError(
            f"Model '{spec.model_id}' produced output shape {tuple(out.shape)}, "
            f"expected (1, {spec.num_classes})"
        )
