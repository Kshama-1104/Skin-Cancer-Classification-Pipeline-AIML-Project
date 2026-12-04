"""Unified experimentation engine for dataset prep, training, evaluation, and comparison."""

from __future__ import annotations

from skin_cancer_pipeline.experiment.config import (
    AugmentationConfig,
    DatasetConfig,
    EarlyStoppingConfig,
    ExperimentConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
)
from skin_cancer_pipeline.experiment.data import (
    DatasetSummary,
    prepare_dataloaders,
    scan_class_folder,
    stratified_split_directory,
)
from skin_cancer_pipeline.experiment.evaluation import EvaluationReport, evaluate_model
from skin_cancer_pipeline.experiment.models import (
    CBAM,
    CBAMTokens,
    CustomCNN,
    FocalLoss,
    ResNetCBAM,
    SUPPORTED_ARCHITECTURES,
    ViTWithTokenCBAM,
    build_model,
)
from skin_cancer_pipeline.experiment.trainer import ExperimentResult, run_experiment, seed_everything
from skin_cancer_pipeline.experiment.visualization import (
    compare_experiment_runs,
    render_confusion_matrix_svg,
    render_model_comparison_svg,
    render_training_curves_svg,
)

__all__ = [
    "AugmentationConfig",
    "CBAM",
    "CBAMTokens",
    "CustomCNN",
    "DatasetConfig",
    "DatasetSummary",
    "EarlyStoppingConfig",
    "EvaluationReport",
    "ExperimentConfig",
    "ExperimentResult",
    "FocalLoss",
    "ModelConfig",
    "OptimizerConfig",
    "ResNetCBAM",
    "SUPPORTED_ARCHITECTURES",
    "SchedulerConfig",
    "ViTWithTokenCBAM",
    "build_model",
    "compare_experiment_runs",
    "evaluate_model",
    "prepare_dataloaders",
    "render_confusion_matrix_svg",
    "render_model_comparison_svg",
    "render_training_curves_svg",
    "run_experiment",
    "scan_class_folder",
    "seed_everything",
    "stratified_split_directory",
]
