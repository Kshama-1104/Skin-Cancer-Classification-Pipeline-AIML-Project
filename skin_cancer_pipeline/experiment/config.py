"""Structured configuration management for reproducible skin cancer experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from skin_cancer_pipeline.exceptions import ConfigurationError
from skin_cancer_pipeline.inference.preprocess import PreprocessConfig


SUPPORTED_OPTIMIZERS = ("adamw", "adamax", "nadam", "sgd", "adam")
SUPPORTED_SCHEDULERS = ("cosine", "onecycle", "step", "none")
SUPPORTED_LOSSES = ("cross_entropy", "focal")
SUPPORTED_MONITORS = ("val_loss", "val_accuracy", "val_macro_f1")


@dataclass
class DatasetConfig:
    """Dataset source paths, splitting ratios, and loader settings."""

    root_dir: str
    train_dir: Optional[str] = None
    val_dir: Optional[str] = None
    test_dir: Optional[str] = None
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    batch_size: int = 16
    num_workers: int = 0
    weighted_sampling: bool = False
    use_class_weights: bool = True

    def validate(self) -> None:
        if not self.root_dir and not (self.train_dir and self.val_dir):
            raise ConfigurationError("DatasetConfig requires `root_dir` or explicit `train_dir` + `val_dir`.")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ConfigurationError(f"Split ratios must sum to 1.0, got {total:.4f}")
        if self.train_ratio <= 0 or self.val_ratio <= 0 or self.test_ratio < 0:
            raise ConfigurationError("train_ratio and val_ratio must be > 0 and test_ratio >= 0")
        if self.batch_size <= 0:
            raise ConfigurationError(f"batch_size must be positive, got {self.batch_size}")
        if self.num_workers < 0:
            raise ConfigurationError(f"num_workers must be >= 0, got {self.num_workers}")


@dataclass
class AugmentationConfig:
    """Training-only augmentation parameters (never applied to val/test splits)."""

    horizontal_flip: bool = True
    vertical_flip: bool = False
    rotation_degrees: float = 15.0
    color_jitter: float = 0.1
    enhancement_params_path: Optional[str] = None

    def validate(self) -> None:
        if self.rotation_degrees < 0:
            raise ConfigurationError("rotation_degrees must be >= 0")
        if self.color_jitter < 0:
            raise ConfigurationError("color_jitter must be >= 0")


@dataclass
class ModelConfig:
    """Architecture selection and regularization hyperparameters."""

    architecture: str = "resnet18_cbam"
    num_classes: Optional[int] = None
    pretrained: bool = False
    dropout: float = 0.3

    def validate(self) -> None:
        if not self.architecture or not self.architecture.strip():
            raise ConfigurationError("ModelConfig.architecture must be non-empty")
        if self.num_classes is not None and self.num_classes < 2:
            raise ConfigurationError(f"num_classes must be >= 2 when specified, got {self.num_classes}")
        if not (0.0 <= self.dropout < 1.0):
            raise ConfigurationError(f"dropout must be in [0.0, 1.0), got {self.dropout}")


@dataclass
class OptimizerConfig:
    """Optimizer, learning rate, and loss function configuration."""

    name: str = "adamw"
    lr: float = 1e-3
    backbone_lr: Optional[float] = None
    weight_decay: float = 1e-4
    momentum: float = 0.9
    loss: str = "cross_entropy"
    label_smoothing: float = 0.0
    focal_gamma: float = 2.0

    def validate(self) -> None:
        if self.name.lower() not in SUPPORTED_OPTIMIZERS:
            raise ConfigurationError(f"Unsupported optimizer={self.name!r}; expected {SUPPORTED_OPTIMIZERS}")
        if self.lr <= 0:
            raise ConfigurationError(f"lr must be > 0, got {self.lr}")
        if self.backbone_lr is not None and self.backbone_lr <= 0:
            raise ConfigurationError(f"backbone_lr must be > 0, got {self.backbone_lr}")
        if self.weight_decay < 0:
            raise ConfigurationError("weight_decay must be >= 0")
        if self.loss.lower() not in SUPPORTED_LOSSES:
            raise ConfigurationError(f"Unsupported loss={self.loss!r}; expected {SUPPORTED_LOSSES}")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ConfigurationError("label_smoothing must be in [0.0, 1.0)")


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration."""

    name: str = "cosine"
    min_lr: float = 1e-6
    step_size: int = 5
    gamma: float = 0.5

    def validate(self) -> None:
        if self.name.lower() not in SUPPORTED_SCHEDULERS:
            raise ConfigurationError(f"Unsupported scheduler={self.name!r}; expected {SUPPORTED_SCHEDULERS}")
        if self.step_size <= 0:
            raise ConfigurationError("step_size must be > 0")


@dataclass
class EarlyStoppingConfig:
    """Early stopping monitor configuration."""

    enabled: bool = True
    monitor: str = "val_loss"
    patience: int = 5
    min_delta: float = 1e-4

    def validate(self) -> None:
        if self.monitor not in SUPPORTED_MONITORS:
            raise ConfigurationError(f"Unsupported monitor={self.monitor!r}; expected {SUPPORTED_MONITORS}")
        if self.patience <= 0:
            raise ConfigurationError("patience must be > 0")
        if self.min_delta < 0:
            raise ConfigurationError("min_delta must be >= 0")


@dataclass
class ExperimentConfig:
    """Top-level configuration controlling an end-to-end training & evaluation run."""

    experiment_name: str = "baseline_experiment"
    output_dir: str = "outputs/experiments"
    seed: int = 42
    epochs: int = 10
    device: str = "auto"
    grad_clip_norm: Optional[float] = 1.0
    dataset: DatasetConfig = field(default_factory=lambda: DatasetConfig(root_dir="used dataset"))
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)

    def validate(self) -> None:
        if not self.experiment_name or not self.experiment_name.strip():
            raise ConfigurationError("experiment_name must be non-empty")
        if self.epochs <= 0:
            raise ConfigurationError(f"epochs must be positive, got {self.epochs}")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ConfigurationError("grad_clip_norm must be > 0 when set")
        self.dataset.validate()
        self.augmentation.validate()
        self.model.validate()
        self.optimizer.validate()
        self.scheduler.validate()
        self.early_stopping.validate()

    def to_dict(self) -> Dict[str, Any]:
        """Convert nested configuration dataclasses into plain Python dictionaries."""
        payload = asdict(self)
        payload["preprocess"] = self.preprocess.to_dict()
        return payload

    def save(self, path: str | Path) -> Path:
        """Persist validated configuration as JSON or YAML."""
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if target.suffix.lower() in {".yml", ".yaml"}:
            target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        else:
            target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        """Construct and validate an ExperimentConfig from a dictionary."""
        if not isinstance(data, dict):
            raise ConfigurationError("ExperimentConfig payload must be a mapping")
        ds_raw = data.get("dataset", {})
        pp_raw = dict(data.get("preprocess", {}))
        if "mean" in pp_raw and isinstance(pp_raw["mean"], list):
            pp_raw["mean"] = tuple(pp_raw["mean"])
        if "std" in pp_raw and isinstance(pp_raw["std"], list):
            pp_raw["std"] = tuple(pp_raw["std"])

        cfg = cls(
            experiment_name=data.get("experiment_name", "baseline_experiment"),
            output_dir=data.get("output_dir", "outputs/experiments"),
            seed=int(data.get("seed", 42)),
            epochs=int(data.get("epochs", 10)),
            device=str(data.get("device", "auto")),
            grad_clip_norm=data.get("grad_clip_norm", 1.0),
            dataset=DatasetConfig(**ds_raw),
            preprocess=PreprocessConfig(**pp_raw),
            augmentation=AugmentationConfig(**data.get("augmentation", {})),
            model=ModelConfig(**data.get("model", {})),
            optimizer=OptimizerConfig(**data.get("optimizer", {})),
            scheduler=SchedulerConfig(**data.get("scheduler", {})),
            early_stopping=EarlyStoppingConfig(**data.get("early_stopping", {})),
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from JSON or YAML file."""
        src = Path(path)
        if not src.is_file():
            raise ConfigurationError(f"Config file not found: {src}")
        text = src.read_text(encoding="utf-8")
        if src.suffix.lower() in {".yml", ".yaml"}:
            raw = yaml.safe_load(text)
        else:
            raw = json.loads(text)
        return cls.from_dict(raw)
