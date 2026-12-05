"""Research evaluation, comparison, usage analytics, subscription, and admin schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ClassificationEvaluationRequest(BaseModel):
    experiment_name: str = Field(min_length=2, max_length=160)
    dataset_name: str = Field(default="supplied_evaluation_set", min_length=2, max_length=120)
    model_id: Optional[str] = None
    architecture: Optional[str] = None
    classes: List[str] = Field(min_length=2)
    y_true: List[int] = Field(min_length=2)
    y_pred: Optional[List[int]] = None
    y_prob: List[List[float]] = Field(min_length=2)


class ResearchExperimentResponse(BaseModel):
    experiment_id: str
    name: str
    task_type: str
    model_id: Optional[str]
    architecture: Optional[str]
    dataset_name: str
    num_samples: int
    classes: List[str]
    metrics: Dict[str, Any]
    confusion_matrix: Optional[List[List[int]]]
    metadata: Dict[str, Any]
    created_at: datetime


class ExperimentComparisonRequest(BaseModel):
    experiment_ids: List[str] = Field(min_length=2, max_length=20)
    primary_metric: Literal["accuracy", "macro_f1", "macro_precision", "macro_recall", "roc_auc"] = "macro_f1"


class ExperimentComparisonResponse(BaseModel):
    primary_metric: str
    best_experiment_id: str
    leaderboard: List[Dict[str, Any]]
    optimization_summary: Optional[Dict[str, Any]] = None


class UsageSummaryResponse(BaseModel):
    period_start: datetime
    subscription_plan: str
    monthly_limit: int
    used_units: int
    remaining_units: int
    total_requests: int
    average_latency_ms: float
    endpoint_breakdown: List[Dict[str, Any]]
    api_key_breakdown: List[Dict[str, Any]]


class SubscriptionPlanResponse(BaseModel):
    code: str
    name: str
    monthly_request_limit: int
    rate_limit_per_minute: int
    concurrent_limit: int
    max_optimization_jobs_per_month: int
    allow_research_endpoints: bool
    allow_optimization_endpoints: bool
    price_cents_monthly: int
    currency: str
    features: Dict[str, Any]
    is_active: bool


class SubscriptionResponse(BaseModel):
    plan_code: str
    plan_name: str
    status: str
    current_period_start: datetime
    current_period_end: datetime
    cancel_at_period_end: bool
    provider_name: Optional[str]
    renewal_metadata: Dict[str, Any]


class CheckoutIntentRequest(BaseModel):
    target_plan_code: Literal["FREE", "DEVELOPER", "RESEARCH", "ENTERPRISE"]
    provider: Literal["stripe", "razorpay"] = "stripe"


class CheckoutIntentResponse(BaseModel):
    invoice_id: str
    provider: str
    target_plan_code: str
    amount_cents: int
    currency: str
    status: str
    message: str


class BillingRecordResponse(BaseModel):
    invoice_id: str
    provider_name: str
    amount_cents: int
    currency: str
    status: str
    verified_signature: bool
    created_at: datetime


class AdminUserUpdateRequest(BaseModel):
    role: Optional[Literal["developer", "researcher", "admin"]] = None
    status: Optional[Literal["active", "suspended", "pending_verification"]] = None
    is_active: Optional[bool] = None
    plan_code: Optional[Literal["FREE", "DEVELOPER", "RESEARCH", "ENTERPRISE"]] = None


class AdminPlanUpdateRequest(BaseModel):
    monthly_request_limit: Optional[int] = Field(default=None, ge=1)
    rate_limit_per_minute: Optional[int] = Field(default=None, ge=1)
    concurrent_limit: Optional[int] = Field(default=None, ge=1)
    max_optimization_jobs_per_month: Optional[int] = Field(default=None, ge=0)
    allow_research_endpoints: Optional[bool] = None
    allow_optimization_endpoints: Optional[bool] = None
    price_cents_monthly: Optional[int] = Field(default=None, ge=0)
    is_active: Optional[bool] = None


class AdminModelUpdateRequest(BaseModel):
    availability_status: Optional[Literal["available", "unavailable"]] = None
    unavailable_reason: Optional[str] = None
    is_default: Optional[bool] = None


class AdminModelRegisterRequest(BaseModel):
    model_id: str = Field(min_length=2, max_length=80)
    name: str = Field(min_length=2, max_length=160)
    architecture: str = Field(min_length=2, max_length=80)
    task_type: Literal["binary_classification", "multiclass_classification"] = "binary_classification"
    class_labels: List[str] = Field(min_length=2)
    framework: Literal["pytorch_state_dict", "torchscript", "keras"] = "pytorch_state_dict"
    checkpoint_path: str = Field(min_length=1, max_length=255)
    sha256_checksum: Optional[str] = Field(default=None, min_length=64, max_length=64)
    image_size: int = Field(default=224, ge=32, le=1024)
    resize_size: int = Field(default=256, ge=32, le=1024)
    preprocess_mode: Literal["resize_crop", "direct_resize"] = "resize_crop"
    normalize_mode: Literal["imagenet", "unit"] = "imagenet"
    version: str = Field(default="1.0.0", min_length=1, max_length=32)
    notes: str = ""
