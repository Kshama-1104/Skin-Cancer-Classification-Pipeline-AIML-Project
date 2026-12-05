"""Research evaluation, experiment metadata, and comparative analytics endpoints."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, get_db, require_research_access
from backend.app.models.entities import ResearchExperiment
from backend.app.repositories.platform_repos import ResearchAndOptimizationRepository
from backend.app.schemas.platform import (
    ClassificationEvaluationRequest,
    ExperimentComparisonRequest,
    ExperimentComparisonResponse,
    ResearchExperimentResponse,
)
from backend.app.services.research.service import ResearchPlatformService


router = APIRouter(prefix="/research", tags=["Research"])


def _to_exp_response(exp: ResearchExperiment) -> ResearchExperimentResponse:
    return ResearchExperimentResponse(
        experiment_id=exp.experiment_id,
        name=exp.name,
        task_type=exp.task_type,
        model_id=exp.model_id,
        architecture=exp.architecture,
        dataset_name=exp.dataset_name,
        num_samples=exp.num_samples,
        classes=list(exp.classes_json),
        metrics=dict(exp.metrics_json),
        confusion_matrix=exp.confusion_matrix_json,
        metadata=dict(exp.metadata_json),
        created_at=exp.created_at,
    )


@router.post("/evaluate", response_model=ResearchExperimentResponse, status_code=status.HTTP_201_CREATED)
def evaluate_classification(
    payload: ClassificationEvaluationRequest,
    principal: AuthPrincipal = Depends(require_research_access),
    db: Session = Depends(get_db),
) -> ResearchExperimentResponse:
    """Compute precision, recall, F1, accuracy, confusion matrix, and ROC-AUC from supplied vectors."""
    exp = ResearchPlatformService.evaluate_classification(
        db,
        user=principal.user,
        experiment_name=payload.experiment_name,
        dataset_name=payload.dataset_name,
        classes=payload.classes,
        y_true=payload.y_true,
        y_prob=payload.y_prob,
        y_pred=payload.y_pred,
        model_id=payload.model_id,
        architecture=payload.architecture,
    )
    return _to_exp_response(exp)


@router.post("/compare", response_model=ExperimentComparisonResponse)
def compare_experiments(
    payload: ExperimentComparisonRequest,
    principal: AuthPrincipal = Depends(require_research_access),
    db: Session = Depends(get_db),
) -> ExperimentComparisonResponse:
    summary = ResearchPlatformService.compare_experiments(
        db,
        actor=principal.user,
        experiment_ids=payload.experiment_ids,
        primary_metric=payload.primary_metric,
        is_admin=(principal.role_name == "admin"),
    )
    return ExperimentComparisonResponse(**summary)


@router.get("/metrics", response_model=Dict[str, Any])
def get_research_metrics(
    principal: AuthPrincipal = Depends(require_research_access),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return aggregate metrics across accessible persisted research experiments and optimization jobs."""
    is_admin = principal.role_name == "admin"
    exps = ResearchAndOptimizationRepository.list_experiments(db, user_id=None if is_admin else principal.user.id)
    jobs = ResearchAndOptimizationRepository.list_optimization_jobs(db, user_id=None if is_admin else principal.user.id)
    return {
        "experiments_count": len(exps),
        "experiments": [
            {
                "experiment_id": e.experiment_id,
                "name": e.name,
                "model_id": e.model_id,
                "accuracy": e.metrics_json.get("accuracy"),
                "macro_f1": e.metrics_json.get("macro_f1"),
                "roc_auc": e.metrics_json.get("roc_auc"),
            }
            for e in exps
        ],
        "optimization_jobs_count": len(jobs),
        "optimization_runs": [
            {
                "job_id": j.job_id,
                "algorithm": j.algorithm,
                "status": j.status,
                "best_fitness": j.best_fitness,
                "eval_count": j.eval_count,
            }
            for j in jobs
        ],
    }


@router.get("/experiments", response_model=List[ResearchExperimentResponse])
def list_experiments(
    principal: AuthPrincipal = Depends(require_research_access),
    db: Session = Depends(get_db),
) -> List[ResearchExperimentResponse]:
    exps = ResearchAndOptimizationRepository.list_experiments(
        db, user_id=None if principal.role_name == "admin" else principal.user.id
    )
    return [_to_exp_response(e) for e in exps]


@router.get("/experiments/{experiment_id}", response_model=ResearchExperimentResponse)
def get_experiment(
    experiment_id: str,
    principal: AuthPrincipal = Depends(require_research_access),
    db: Session = Depends(get_db),
) -> ResearchExperimentResponse:
    exp = ResearchPlatformService.get_experiment(
        db,
        experiment_id=experiment_id,
        actor=principal.user,
        is_admin=(principal.role_name == "admin"),
    )
    return _to_exp_response(exp)
