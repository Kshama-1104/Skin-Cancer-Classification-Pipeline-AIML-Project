"""Unified PyTorch training engine with monitoring, checkpointing, and reproducible metadata."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, Adamax, NAdam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, StepLR

from skin_cancer_pipeline.exceptions import CheckpointError, ConfigurationError
from skin_cancer_pipeline.experiment.config import EarlyStoppingConfig, ExperimentConfig
from skin_cancer_pipeline.experiment.data import prepare_dataloaders
from skin_cancer_pipeline.experiment.evaluation import evaluate_model
from skin_cancer_pipeline.experiment.models import FocalLoss, build_model, build_param_groups
from skin_cancer_pipeline.experiment.visualization import (
    render_confusion_matrix_svg,
    render_training_curves_svg,
)
from skin_cancer_pipeline.inference.preprocess import (
    compute_file_sha256,
    extract_state_dict,
    safe_load_checkpoint,
)
from skin_cancer_pipeline.logging_utils import get_logger


LOGGER = get_logger(__name__)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_pref: str) -> torch.device:
    """Resolve explicit or automatic execution device."""
    pref = device_pref.strip().lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


class EarlyStoppingMonitor:
    """Track validation metric improvements and trigger early stopping cleanly."""

    def __init__(self, cfg: EarlyStoppingConfig) -> None:
        self.cfg = cfg
        self.mode = "min" if cfg.monitor == "val_loss" else "max"
        self.best_value: float = float("inf") if self.mode == "min" else float("-inf")
        self.best_epoch: int = 0
        self.wait: int = 0
        self.stopped_early: bool = False

    def is_improvement(self, current: float) -> bool:
        if self.mode == "min":
            return current < (self.best_value - self.cfg.min_delta)
        return current > (self.best_value + self.cfg.min_delta)

    def step(self, epoch: int, metrics: Dict[str, Any]) -> bool:
        """Update monitor; returns True when current epoch achieved a new best score."""
        current = float(metrics[self.cfg.monitor])
        if self.is_improvement(current):
            self.best_value = current
            self.best_epoch = epoch
            self.wait = 0
            return True
        if self.cfg.enabled:
            self.wait += 1
            if self.wait >= self.cfg.patience:
                self.stopped_early = True
        return False


@dataclass
class ExperimentResult:
    """Structured summary produced upon completing a training & evaluation run."""

    run_dir: Path
    best_checkpoint_path: Path
    best_checkpoint_sha256: str
    last_checkpoint_path: Path
    best_epoch: int
    epochs_ran: int
    stopped_early: bool
    classes: List[str]
    history: List[Dict[str, Any]]
    val_report: Dict[str, Any]
    test_report: Optional[Dict[str, Any]]
    metadata_path: Path
    curves_svg_path: Path
    confusion_matrix_svg_path: Path


def _build_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    param_groups = build_param_groups(
        model,
        head_lr=cfg.optimizer.lr,
        backbone_lr=cfg.optimizer.backbone_lr,
    )
    opt_name = cfg.optimizer.name.lower()
    wd = cfg.optimizer.weight_decay
    if opt_name == "adamw":
        return AdamW(param_groups, weight_decay=wd)
    if opt_name == "adamax":
        return Adamax(param_groups, weight_decay=wd)
    if opt_name == "nadam":
        return NAdam(param_groups, weight_decay=wd)
    if opt_name == "adam":
        return Adam(param_groups, weight_decay=wd)
    if opt_name == "sgd":
        return SGD(param_groups, momentum=cfg.optimizer.momentum, nesterov=True, weight_decay=wd)
    raise ConfigurationError(f"Unsupported optimizer: {opt_name!r}")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: ExperimentConfig,
    steps_per_epoch: int,
):
    sched_name = cfg.scheduler.name.lower()
    if sched_name == "none":
        return None, False
    if sched_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.scheduler.min_lr), False
    if sched_name == "step":
        return StepLR(optimizer, step_size=cfg.scheduler.step_size, gamma=cfg.scheduler.gamma), False
    if sched_name == "onecycle":
        max_lrs = [group["lr"] for group in optimizer.param_groups]
        return (
            OneCycleLR(
                optimizer,
                max_lr=max_lrs,
                epochs=max(1, cfg.epochs),
                steps_per_epoch=max(1, steps_per_epoch),
            ),
            True,
        )
    raise ConfigurationError(f"Unsupported scheduler: {sched_name!r}")


def _build_criterion(cfg: ExperimentConfig, class_weights: Optional[torch.Tensor], device: torch.device) -> nn.Module:
    w = class_weights.to(device) if class_weights is not None else None
    loss_name = cfg.optimizer.loss.lower()
    if loss_name == "focal":
        return FocalLoss(
            gamma=cfg.optimizer.focal_gamma,
            weight=w,
            label_smoothing=cfg.optimizer.label_smoothing,
        )
    return nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.optimizer.label_smoothing)


def run_experiment(
    cfg: ExperimentConfig,
    resume_from: Optional[str | Path] = None,
    resume_sha256: Optional[str] = None,
) -> ExperimentResult:
    """Execute end-to-end dataset validation, model training, evaluation, and artifact persistence."""
    cfg.validate()
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)

    run_dir = Path(cfg.output_dir) / cfg.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")

    LOGGER.info("Starting experiment '%s' on device=%s", cfg.experiment_name, device)
    summary, loaders, class_weights = prepare_dataloaders(
        ds_cfg=cfg.dataset,
        preprocess_cfg=cfg.preprocess,
        aug_cfg=cfg.augmentation,
        seed=cfg.seed,
        working_split_dir=run_dir / "prepared_splits",
    )

    num_classes = len(summary.classes)
    if cfg.model.num_classes is not None and cfg.model.num_classes != num_classes:
        raise ConfigurationError(
            f"Config num_classes={cfg.model.num_classes} disagrees with dataset classes={num_classes} ({summary.classes})"
        )

    model = build_model(
        architecture=cfg.model.architecture,
        num_classes=num_classes,
        pretrained=cfg.model.pretrained,
        dropout=cfg.model.dropout,
        image_size=cfg.preprocess.image_size,
    ).to(device)

    if resume_from is not None:
        raw_state = safe_load_checkpoint(resume_from, device=device, expected_sha256=resume_sha256)
        state = extract_state_dict(raw_state)
        try:
            model.load_state_dict(state, strict=True)
        except Exception as exc:
            raise CheckpointError(f"Failed restoring checkpoint {resume_from}: {exc}") from exc
        LOGGER.info("Restored initial weights safely from %s", resume_from)

    criterion = _build_criterion(cfg, class_weights, device)
    optimizer = _build_optimizer(model, cfg)
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    scheduler, step_per_batch = _build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    monitor = EarlyStoppingMonitor(cfg.early_stopping)

    best_ckpt_path = run_dir / "best_model.pt"
    last_ckpt_path = run_dir / "last_model.pt"
    history: List[Dict[str, Any]] = []
    start_time = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            if cfg.grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            if scheduler is not None and step_per_batch:
                scheduler.step()

            train_loss_sum += float(loss.item()) * inputs.size(0)
            preds = torch.argmax(logits, dim=1)
            train_correct += int((preds == targets).sum().item())
            train_total += inputs.size(0)

        if scheduler is not None and not step_per_batch:
            scheduler.step()

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)

        val_eval = evaluate_model(
            model=model,
            loader=val_loader,
            classes=summary.classes,
            device=device,
            criterion=criterion,
            split_name="val",
        )
        epoch_record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": float(val_eval.average_loss if val_eval.average_loss is not None else 0.0),
            "val_accuracy": val_eval.accuracy,
            "val_macro_f1": val_eval.macro_f1,
            "val_roc_auc": val_eval.roc_auc,
        }
        history.append(epoch_record)

        improved = monitor.step(epoch, epoch_record)
        torch.save(model.state_dict(), last_ckpt_path)
        if improved or not best_ckpt_path.exists():
            torch.save(model.state_dict(), best_ckpt_path)

        LOGGER.info(
            "Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f val_f1=%.4f%s",
            epoch,
            cfg.epochs,
            train_loss,
            train_acc,
            epoch_record["val_loss"],
            val_eval.accuracy,
            val_eval.macro_f1,
            " [BEST]" if improved else "",
        )

        if monitor.stopped_early:
            LOGGER.info("Early stopping triggered at epoch %d (best epoch=%d)", epoch, monitor.best_epoch)
            break

    elapsed = time.perf_counter() - start_time
    best_sha256 = compute_file_sha256(best_ckpt_path)
    last_sha256 = compute_file_sha256(last_ckpt_path)

    # Restore best checkpoint cleanly before final automated validation / held-out test evaluations
    best_state = extract_state_dict(safe_load_checkpoint(best_ckpt_path, device=device, expected_sha256=best_sha256))
    model.load_state_dict(best_state, strict=True)

    final_val_report = evaluate_model(
        model=model,
        loader=val_loader,
        classes=summary.classes,
        device=device,
        criterion=criterion,
        split_name="val",
    )
    final_val_report.save_json(run_dir / "val_evaluation.json")

    final_test_dict: Optional[Dict[str, Any]] = None
    cm_target = final_val_report
    if "test" in loaders:
        final_test_report = evaluate_model(
            model=model,
            loader=loaders["test"],
            classes=summary.classes,
            device=device,
            criterion=criterion,
            split_name="test",
        )
        final_test_report.save_json(run_dir / "test_evaluation.json")
        final_test_dict = final_test_report.to_dict()
        cm_target = final_test_report

    curves_svg = render_training_curves_svg(
        history=history,
        out_path=run_dir / "training_curves.svg",
        title=f"{cfg.experiment_name} ({cfg.model.architecture})",
    )
    cm_svg = render_confusion_matrix_svg(
        matrix=cm_target.confusion_matrix,
        classes=summary.classes,
        out_path=run_dir / "confusion_matrix.svg",
        title=f"{cfg.experiment_name} — {cm_target.split_name.upper()} Confusion Matrix",
    )
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "labels.json").write_text(json.dumps(summary.classes, indent=2), encoding="utf-8")

    param_count = sum(p.numel() for p in model.parameters())
    metadata = {
        "experiment_name": cfg.experiment_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "device": str(device),
        "seed": cfg.seed,
        "architecture": cfg.model.architecture,
        "num_parameters": param_count,
        "optimizer": cfg.optimizer.name,
        "scheduler": cfg.scheduler.name,
        "loss": cfg.optimizer.loss,
        "num_classes": num_classes,
        "classes": summary.classes,
        "split_counts": summary.split_counts,
        "epochs_ran": len(history),
        "best_epoch": monitor.best_epoch or len(history),
        "best_monitored_metric": cfg.early_stopping.monitor,
        "best_monitored_value": monitor.best_value,
        "stopped_early": monitor.stopped_early,
        "elapsed_seconds": float(elapsed),
        "best_checkpoint_path": str(best_ckpt_path),
        "best_checkpoint_sha256": best_sha256,
        "last_checkpoint_path": str(last_ckpt_path),
        "last_checkpoint_sha256": last_sha256,
        "val_evaluation": final_val_report.to_dict(),
        "test_evaluation": final_test_dict,
    }
    metadata_path = run_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return ExperimentResult(
        run_dir=run_dir,
        best_checkpoint_path=best_ckpt_path,
        best_checkpoint_sha256=best_sha256,
        last_checkpoint_path=last_ckpt_path,
        best_epoch=monitor.best_epoch or len(history),
        epochs_ran=len(history),
        stopped_early=monitor.stopped_early,
        classes=summary.classes,
        history=history,
        val_report=final_val_report.to_dict(),
        test_report=final_test_dict,
        metadata_path=metadata_path,
        curves_svg_path=curves_svg,
        confusion_matrix_svg_path=cm_svg,
    )
