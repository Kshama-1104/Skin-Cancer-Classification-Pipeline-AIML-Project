"""Image preprocessing, enhancement, and metaheuristic optimization schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


class EnhancementMethodDescriptor(BaseModel):
    name: str
    parameter_count: int
    parameters: List[Dict[str, Any]]
    description: str


class PreprocessResponse(BaseModel):
    request_id: str
    mode: str
    normalize_mode: str
    image_size: int
    resize_size: int
    original_dimensions: Dict[str, int]
    output_tensor_shape: List[int]
    channel_stats: Dict[str, List[float]]
    preview_artifact_id: str
    download_url: str
    processing_time_ms: float


class EnhanceImageRequest(BaseModel):
    clahe_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    clahe_clip: float = Field(default=2.5, ge=1.0, le=8.0)
    clahe_tile: Tuple[int, int] = (8, 8)
    brightness: float = Field(default=1.05, ge=0.5, le=1.7)
    contrast: float = Field(default=1.15, ge=0.5, le=1.7)
    saturation: float = Field(default=1.0, ge=0.5, le=1.7)
    hue: float = Field(default=0.0, ge=-0.2, le=0.2)
    blur_sigma: float = Field(default=0.2, ge=0.0, le=3.0)
    sharpen: float = Field(default=0.6, ge=0.0, le=2.0)
    noise_std: float = Field(default=0.0, ge=0.0, le=0.05)
    unsharp_prob: float = Field(default=0.5, ge=0.0, le=1.0)


class EnhanceImageResponse(BaseModel):
    request_id: str
    artifact_id: str
    download_url: str
    image_dimensions: Dict[str, int]
    quality_metrics_before: Dict[str, float]
    quality_metrics_after: Dict[str, float]
    parameters_applied: Dict[str, Any]
    processing_time_ms: float


OptimizationAlgoName = Literal[
    "pso",
    "gwo",
    "woa",
    "ga",
    "hho",
    "hybrid_sequential",
    "hybrid_adaptive",
]


class OptimizationAlgorithmInfo(BaseModel):
    algorithm: str
    family: str
    description: str
    supports_adaptive_schedule: bool


class OptimizationRunRequest(BaseModel):
    algorithm: OptimizationAlgoName = "hybrid_adaptive"
    pop_size: int = Field(default=6, ge=4, le=12)
    max_iter: int = Field(default=4, ge=1, le=15)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    max_images: int = Field(default=4, ge=1, le=20)
    entropy_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    contrast_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    edge_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    run_inline: bool = Field(
        default=False,
        description="If false, dispatches optimization cleanly to background worker and returns queued job status.",
    )


class OptimizationJobStatusResponse(BaseModel):
    job_id: str
    algorithm: str
    status: str
    cancel_requested: bool
    config: Dict[str, Any]
    eval_count: int
    execution_time_seconds: Optional[float]
    error_message: Optional[str]
    created_at: datetime
    started_at: Optional[datetime]
    completed_at: Optional[datetime]


class OptimizationJobResultResponse(BaseModel):
    job_id: str
    algorithm: str
    status: str
    best_fitness: Optional[float]
    best_vector: Optional[List[float]]
    best_params: Optional[Dict[str, Any]]
    convergence_history: Optional[List[float]]
    eval_count: int
    execution_time_seconds: Optional[float]
    completed_at: Optional[datetime]
