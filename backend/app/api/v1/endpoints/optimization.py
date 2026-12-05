"""Metaheuristic optimization endpoints (algorithms catalog, async/inline job run, status, results, cancel)."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, get_db, require_optimization_access
from backend.app.core.exceptions import QuotaExceededError, ValidationPlatformError
from backend.app.repositories.platform_repos import UsageAndAuditRepository
from backend.app.schemas.optimization import (
    OptimizationAlgorithmInfo,
    OptimizationJobResultResponse,
    OptimizationJobStatusResponse,
    OptimizationRunRequest,
)
from backend.app.services.optimization.service import OptimizationPlatformService


router = APIRouter(prefix="/optimization", tags=["Optimization"])


@router.get("/algorithms", response_model=List[OptimizationAlgorithmInfo])
def list_algorithms(
    principal: AuthPrincipal = Depends(require_optimization_access),
) -> List[OptimizationAlgorithmInfo]:
    del principal
    return [OptimizationAlgorithmInfo(**a) for a in OptimizationPlatformService.list_algorithms()]


@router.post("/run", response_model=OptimizationJobStatusResponse, status_code=status.HTTP_202_ACCEPTED)
def start_optimization_job(
    payload: OptimizationRunRequest,
    request: Request,
    principal: AuthPrincipal = Depends(require_optimization_access),
    db: Session = Depends(get_db),
) -> OptimizationJobStatusResponse:
    monthly_jobs = UsageAndAuditRepository.count_monthly_optimization_jobs(db, principal.user.id)
    if monthly_jobs >= principal.plan.max_optimization_jobs_per_month:
        raise QuotaExceededError(
            f"Monthly optimization job limit ({principal.plan.max_optimization_jobs_per_month}) reached for plan '{principal.plan.code}'."
        )
    svc: OptimizationPlatformService = request.app.state.optimization_service
    job = svc.create_and_dispatch_job(
        db,
        user=principal.user,
        algorithm=payload.algorithm,
        pop_size=payload.pop_size,
        max_iter=payload.max_iter,
        seed=payload.seed,
        max_images=payload.max_images,
        entropy_weight=payload.entropy_weight,
        contrast_weight=payload.contrast_weight,
        edge_weight=payload.edge_weight,
        run_inline=payload.run_inline,
    )
    return OptimizationJobStatusResponse(
        job_id=job.job_id,
        algorithm=job.algorithm,
        status=job.status,
        cancel_requested=job.cancel_requested,
        config=dict(job.config_json or {}),
        eval_count=job.eval_count,
        execution_time_seconds=job.execution_time_seconds,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


@router.get("/jobs/{job_id}", response_model=OptimizationJobStatusResponse)
def get_optimization_job_status(
    job_id: str,
    principal: AuthPrincipal = Depends(require_optimization_access),
    db: Session = Depends(get_db),
) -> OptimizationJobStatusResponse:
    job = OptimizationPlatformService.get_job_for_actor(
        db,
        job_id=job_id,
        actor=principal.user,
        is_admin=(principal.role_name == "admin"),
    )
    return OptimizationJobStatusResponse(
        job_id=job.job_id,
        algorithm=job.algorithm,
        status=job.status,
        cancel_requested=job.cancel_requested,
        config=dict(job.config_json or {}),
        eval_count=job.eval_count,
        execution_time_seconds=job.execution_time_seconds,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


@router.get("/jobs/{job_id}/results", response_model=OptimizationJobResultResponse)
def get_optimization_job_results(
    job_id: str,
    principal: AuthPrincipal = Depends(require_optimization_access),
    db: Session = Depends(get_db),
) -> OptimizationJobResultResponse:
    job = OptimizationPlatformService.get_job_for_actor(
        db,
        job_id=job_id,
        actor=principal.user,
        is_admin=(principal.role_name == "admin"),
    )
    if job.status not in ("completed", "cancelled"):
        raise ValidationPlatformError(f"Optimization job '{job_id}' is currently '{job.status}'; results unavailable.")
    return OptimizationJobResultResponse(
        job_id=job.job_id,
        algorithm=job.algorithm,
        status=job.status,
        best_fitness=job.best_fitness,
        best_vector=job.best_vector_json,
        best_params=job.best_params_json,
        convergence_history=job.convergence_history_json,
        eval_count=job.eval_count,
        execution_time_seconds=job.execution_time_seconds,
        completed_at=job.completed_at,
    )


@router.post("/jobs/{job_id}/cancel", response_model=OptimizationJobStatusResponse)
def cancel_optimization_job(
    job_id: str,
    principal: AuthPrincipal = Depends(require_optimization_access),
    db: Session = Depends(get_db),
) -> OptimizationJobStatusResponse:
    job = OptimizationPlatformService.cancel_job(
        db,
        job_id=job_id,
        actor=principal.user,
        is_admin=(principal.role_name == "admin"),
    )
    return OptimizationJobStatusResponse(
        job_id=job.job_id,
        algorithm=job.algorithm,
        status=job.status,
        cancel_requested=job.cancel_requested,
        config=dict(job.config_json or {}),
        eval_count=job.eval_count,
        execution_time_seconds=job.execution_time_seconds,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )
