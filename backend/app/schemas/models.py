"""Model registry schemas reflecting verified vs unavailable checkpoints truthfully."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ModelRegistryResponse(BaseModel):
    model_id: str
    name: str
    architecture: str
    task_type: str
    supported_class_count: int
    class_labels: List[str]
    framework: str
    checkpoint_path: str
    sha256_checksum: Optional[str]
    input_dimensions: Dict[str, Any]
    preprocess_config: Dict[str, Any]
    availability_status: str
    unavailable_reason: Optional[str]
    version: str
    is_default: bool
    is_verified: bool
    metadata: Dict[str, Any]
    updated_at: datetime


class ModelStatusResponse(BaseModel):
    model_id: str
    availability_status: str
    is_verified: bool
    checkpoint_exists: bool
    runtime_ready: bool
    sha256_checksum: Optional[str]
    reason: Optional[str]
    checked_at: datetime


class ClassificationResponse(BaseModel):
    request_id: str
    model_id: str
    model_version: str
    architecture: str
    predicted_class: str
    predicted_index: int
    class_probabilities: Dict[str, float]
    confidence_score: float
    processing_time_ms: float
    timestamp: datetime
    research_disclaimer: str = Field(
        default=(
            "ACADEMIC RESEARCH ONLY: Outputs reflect model probability scores from experimental checkpoints "
            "and are NOT medical diagnoses or clinically validated assessments."
        )
    )
