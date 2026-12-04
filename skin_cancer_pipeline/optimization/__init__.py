"""Integrated hybrid metaheuristic optimization & image enhancement platform."""

from __future__ import annotations

from skin_cancer_pipeline.optimization.algorithms import (
    AdaptiveHybridController,
    OptimizationRunResult,
    SUPPORTED_ALGORITHMS,
    ga_step,
    gwo_step,
    hho_step,
    pso_step,
    run_optimizer,
    woa_step,
)
from skin_cancer_pipeline.optimization.analysis import (
    benchmark_optimizers,
    render_convergence_svg,
    render_sensitivity_svg,
    run_enhancement_ablation,
    run_parameter_sensitivity,
)
from skin_cancer_pipeline.optimization.enhancement import (
    EnhancementParams,
    NUM_ENHANCEMENT_DIMS,
    PARAM_SPECS,
    apply_enhancement_pil,
    decode_vector,
    encode_params,
    enhance_directory,
    enhance_image_array,
)
from skin_cancer_pipeline.optimization.fitness import (
    FitnessWeights,
    ImageEnhancementObjective,
    collect_image_paths,
    compute_image_quality_metrics,
)

__all__ = [
    "AdaptiveHybridController",
    "EnhancementParams",
    "FitnessWeights",
    "ImageEnhancementObjective",
    "NUM_ENHANCEMENT_DIMS",
    "OptimizationRunResult",
    "PARAM_SPECS",
    "SUPPORTED_ALGORITHMS",
    "apply_enhancement_pil",
    "benchmark_optimizers",
    "collect_image_paths",
    "compute_image_quality_metrics",
    "decode_vector",
    "encode_params",
    "enhance_directory",
    "enhance_image_array",
    "ga_step",
    "gwo_step",
    "hho_step",
    "pso_step",
    "render_convergence_svg",
    "render_sensitivity_svg",
    "run_enhancement_ablation",
    "run_optimizer",
    "run_parameter_sensitivity",
    "woa_step",
]
