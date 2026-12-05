"""Research evaluation and comparison services backed by scikit-learn and database experiments."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional
import uuid

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from sqlalchemy.orm import Session

from backend.app.core.exceptions import AuthorizationError, NotFoundError, ValidationPlatformError
from backend.app.models.entities import ResearchExperiment, User
from backend.app.repositories.platform_repos import ResearchAndOptimizationRepository


class ResearchPlatformService:
    """Computes verifiable metrics from supplied ground-truth/prediction vectors and compares experiments."""

    @staticmethod
    def evaluate_classification(
        db: Session,
        *,
        user: User,
        experiment_name: str,
        dataset_name: str,
        classes: List[str],
        y_true: List[int],
        y_prob: List[List[float]],
        y_pred: Optional[List[int]] = None,
        model_id: Optional[str] = None,
        architecture: Optional[str] = None,
    ) -> ResearchExperiment:
        num_classes = len(classes)
        n = len(y_true)
        if len(y_prob) != n:
            raise ValidationPlatformError("y_prob length must match y_true length.")
        if y_pred is not None and len(y_pred) != n:
            raise ValidationPlatformError("y_pred length must match y_true length.")
        if any(len(row) != num_classes for row in y_prob):
            raise ValidationPlatformError(f"Every y_prob entry must have length {num_classes} matching classes.")
        if any(lbl < 0 or lbl >= num_classes for lbl in y_true):
            raise ValidationPlatformError(f"y_true values must lie in [0, {num_classes - 1}].")

        y_true_arr = np.asarray(y_true, dtype=np.int64)
        y_prob_arr = np.asarray(y_prob, dtype=np.float64)
        if y_pred is not None:
            if any(p < 0 or p >= num_classes for p in y_pred):
                raise ValidationPlatformError(f"y_pred values must lie in [0, {num_classes - 1}].")
            y_pred_arr = np.asarray(y_pred, dtype=np.int64)
        else:
            y_pred_arr = np.argmax(y_prob_arr, axis=1)

        labels = list(range(num_classes))
        acc = float(accuracy_score(y_true_arr, y_pred_arr))
        m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
        )
        w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
        )
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()
        clf_rep = classification_report(
            y_true_arr, y_pred_arr, labels=labels, target_names=classes, output_dict=True, zero_division=0
        )

        roc_auc: Optional[float] = None
        unique_true = set(y_true)
        if len(unique_true) >= 2:
            if num_classes == 2 and len(unique_true) == 2:
                roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr[:, 1]))
            elif len(unique_true) == num_classes:
                y_bin = label_binarize(y_true_arr, classes=labels)
                roc_auc = float(roc_auc_score(y_bin, y_prob_arr, average="macro", multi_class="ovr"))

        support = Counter(y_true)
        metrics = {
            "accuracy": round(acc, 6),
            "macro_precision": round(float(m_prec), 6),
            "macro_recall": round(float(m_rec), 6),
            "macro_f1": round(float(m_f1), 6),
            "weighted_precision": round(float(w_prec), 6),
            "weighted_recall": round(float(w_rec), 6),
            "weighted_f1": round(float(w_f1), 6),
            "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
            "class_support": {classes[i]: int(support.get(i, 0)) for i in labels},
            "per_class_report": clf_rep,
        }

        exp = ResearchAndOptimizationRepository.create_experiment(
            db,
            experiment_id=str(uuid.uuid4()),
            user_id=user.id,
            name=experiment_name.strip(),
            task_type="binary_classification" if num_classes == 2 else "multiclass_classification",
            model_id=model_id,
            architecture=architecture,
            dataset_name=dataset_name.strip(),
            num_samples=n,
            classes_json=list(classes),
            metrics_json=metrics,
            confusion_matrix_json=cm,
            metadata_json={
                "source": "user_supplied_evaluation_vectors",
                "disclaimer": "Metrics reflect supplied data only; not external clinical validation.",
            },
        )
        db.flush()
        db.refresh(exp)
        return exp

    @staticmethod
    def get_experiment(db: Session, *, experiment_id: str, actor: User, is_admin: bool = False) -> ResearchExperiment:
        exp = ResearchAndOptimizationRepository.get_experiment(db, experiment_id)
        if exp is None:
            raise NotFoundError(f"Experiment '{experiment_id}' not found.")
        if exp.user_id != actor.id and not is_admin:
            raise AuthorizationError("You do not have access to this research experiment.")
        return exp

    @staticmethod
    def compare_experiments(
        db: Session,
        *,
        actor: User,
        experiment_ids: List[str],
        primary_metric: str,
        is_admin: bool = False,
    ) -> Dict[str, Any]:
        entries: List[Dict[str, Any]] = []
        for exp_id in experiment_ids:
            exp = ResearchPlatformService.get_experiment(db, experiment_id=exp_id, actor=actor, is_admin=is_admin)
            score = exp.metrics_json.get(primary_metric)
            entries.append(
                {
                    "experiment_id": exp.experiment_id,
                    "name": exp.name,
                    "model_id": exp.model_id,
                    "architecture": exp.architecture,
                    "dataset_name": exp.dataset_name,
                    "num_samples": exp.num_samples,
                    "primary_metric_value": float(score) if score is not None else -1.0,
                    "metrics": exp.metrics_json,
                }
            )
        entries.sort(key=lambda item: item["primary_metric_value"], reverse=True)

        jobs = ResearchAndOptimizationRepository.list_optimization_jobs(
            db, user_id=None if is_admin else actor.id, limit=25
        )
        completed_jobs = [j for j in jobs if j.status == "completed" and j.best_fitness is not None]
        opt_summary = None
        if completed_jobs:
            top_job = max(completed_jobs, key=lambda j: float(j.best_fitness or -1e9))
            opt_summary = {
                "completed_jobs": len(completed_jobs),
                "top_job_id": top_job.job_id,
                "top_algorithm": top_job.algorithm,
                "top_fitness": top_job.best_fitness,
            }

        return {
            "primary_metric": primary_metric,
            "best_experiment_id": entries[0]["experiment_id"],
            "leaderboard": entries,
            "optimization_summary": opt_summary,
        }
