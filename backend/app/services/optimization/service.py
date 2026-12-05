"""Metaheuristic optimization service integrating PSO, GWO, WOA, GA, HHO, and hybrid controllers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
import uuid

from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AuthorizationError,
    NotFoundError,
    ValidationPlatformError,
)
from backend.app.models.entities import OptimizationJob, User
from backend.app.repositories.platform_repos import ResearchAndOptimizationRepository
from skin_cancer_pipeline.optimization.algorithms import SUPPORTED_ALGORITHMS, run_optimizer
from skin_cancer_pipeline.optimization.fitness import FitnessWeights, ImageEnhancementObjective


class JobCancelledException(RuntimeError):
    """Internal signal raised cleanly inside wrapped objective when cancel is requested or timed out."""


ALGORITHM_CATALOG: List[Dict[str, Any]] = [
    {
        "algorithm": "pso",
        "family": "Swarm Intelligence",
        "description": "Particle Swarm Optimization velocity/position updates over [0, 1]^11 enhancement parameters.",
        "supports_adaptive_schedule": False,
    },
    {
        "algorithm": "gwo",
        "family": "Swarm Intelligence",
        "description": "Grey Wolf Optimizer alpha/beta/delta encirclement search.",
        "supports_adaptive_schedule": False,
    },
    {
        "algorithm": "woa",
        "family": "Bio-Inspired Swarm",
        "description": "Whale Optimization Algorithm shrinking encircling and spiral bubble-net updates.",
        "supports_adaptive_schedule": False,
    },
    {
        "algorithm": "ga",
        "family": "Evolutionary",
        "description": "Elitist Genetic Algorithm with single-point crossover and Gaussian mutation.",
        "supports_adaptive_schedule": False,
    },
    {
        "algorithm": "hho",
        "family": "Swarm Intelligence",
        "description": "Harris Hawks Optimization escaping-energy exploration and soft/hard besiege.",
        "supports_adaptive_schedule": False,
    },
    {
        "algorithm": "hybrid_sequential",
        "family": "Hybrid Metaheuristic",
        "description": "Sequential chaining of PSO -> GWO -> WOA -> GA -> HHO per generation.",
        "supports_adaptive_schedule": False,
    },
    {
        "algorithm": "hybrid_adaptive",
        "family": "Adaptive Hybrid Metaheuristic",
        "description": "Stagnation-aware adaptive controller switching between balanced exploitation and exploration boost.",
        "supports_adaptive_schedule": True,
    },
]


def _default_sample_paths(repo_root: Path, max_images: int) -> List[Path]:
    checker_dir = (repo_root / "skin cancer checker").resolve()
    candidates = sorted(p for p in checker_dir.glob("*.png") if p.is_file())
    if not candidates:
        raise ValidationPlatformError("No repository sample lesion images available for default objective.")
    return candidates[: max(1, max_images)]


def execute_optimization_job(
    *,
    job_id: str,
    session_factory: sessionmaker[Session],
    settings: Settings,
    image_paths: Optional[Sequence[Path]] = None,
) -> None:
    """Execute a persisted OptimizationJob cleanly with cancellation and time-limit guards."""
    with session_factory() as db:
        job = ResearchAndOptimizationRepository.get_optimization_job(db, job_id)
        if job is None:
            return
        if job.cancel_requested or job.status == "cancelled":
            job.status = "cancelled"
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
            return
        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        cfg = dict(job.config_json or {})
        algorithm = job.algorithm
        db.commit()

    start_mono = time.monotonic()
    try:
        paths = list(image_paths) if image_paths else _default_sample_paths(settings.repo_root, int(cfg.get("max_images", 4)))
        weights = FitnessWeights(
            entropy=float(cfg.get("entropy_weight", 0.45)),
            contrast=float(cfg.get("contrast_weight", 0.30)),
            edge=float(cfg.get("edge_weight", 0.25)),
        )
        objective = ImageEnhancementObjective(
            image_paths=paths,
            weights=weights,
            seed=int(cfg.get("seed", 42)),
            eval_max_side=96,
        )

        def _guarded_eval(vector):
            with session_factory() as check_db:
                live = ResearchAndOptimizationRepository.get_optimization_job(check_db, job_id)
                if live is not None and live.cancel_requested:
                    raise JobCancelledException("Job cancelled by requester.")
            if (time.monotonic() - start_mono) > settings.optimization_max_time_seconds:
                raise TimeoutError(
                    f"Optimization exceeded maximum runtime of {settings.optimization_max_time_seconds}s."
                )
            return objective.evaluate(vector)

        res = run_optimizer(
            algorithm=algorithm,
            objective_fn=_guarded_eval,
            pop_size=int(cfg.get("pop_size", 6)),
            max_iter=int(cfg.get("max_iter", 4)),
            seed=int(cfg.get("seed", 42)),
        )

        with session_factory() as db:
            job = ResearchAndOptimizationRepository.get_optimization_job(db, job_id)
            if job is None:
                return
            if job.cancel_requested:
                job.status = "cancelled"
            else:
                job.status = "completed"
                job.best_vector_json = res.best_vector
                job.best_params_json = res.best_params.to_dict()
                job.best_fitness = res.best_fitness
                job.convergence_history_json = res.convergence_history
                job.eval_count = res.eval_count
                job.execution_time_seconds = res.runtime_seconds
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
    except JobCancelledException:
        with session_factory() as db:
            job = ResearchAndOptimizationRepository.get_optimization_job(db, job_id)
            if job is not None:
                job.status = "cancelled"
                job.execution_time_seconds = round(time.monotonic() - start_mono, 4)
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
    except Exception as exc:  # noqa: BLE001
        with session_factory() as db:
            job = ResearchAndOptimizationRepository.get_optimization_job(db, job_id)
            if job is not None:
                job.status = "failed"
                job.error_message = str(exc)
                job.execution_time_seconds = round(time.monotonic() - start_mono, 4)
                job.completed_at = datetime.now(timezone.utc)
                db.commit()


class OptimizationPlatformService:
    """Schedules, executes, inspects, and safely cancels optimization jobs."""

    def __init__(self, settings: Settings, session_factory: sessionmaker[Session]) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="opt-worker")

    @staticmethod
    def list_algorithms() -> List[Dict[str, Any]]:
        return ALGORITHM_CATALOG

    def create_and_dispatch_job(
        self,
        db: Session,
        *,
        user: User,
        algorithm: str,
        pop_size: int,
        max_iter: int,
        seed: int,
        max_images: int,
        entropy_weight: float,
        contrast_weight: float,
        edge_weight: float,
        run_inline: bool,
    ) -> OptimizationJob:
        if algorithm not in SUPPORTED_ALGORITHMS:
            raise ValidationPlatformError(f"Unsupported algorithm '{algorithm}'.")
        if pop_size > self.settings.optimization_max_pop:
            raise ValidationPlatformError(f"pop_size exceeds limit ({self.settings.optimization_max_pop}).")
        if max_iter > self.settings.optimization_max_iter:
            raise ValidationPlatformError(f"max_iter exceeds limit ({self.settings.optimization_max_iter}).")
        if max_images > self.settings.optimization_max_images:
            raise ValidationPlatformError(f"max_images exceeds limit ({self.settings.optimization_max_images}).")

        weight_sum = entropy_weight + contrast_weight + edge_weight
        if weight_sum <= 0.0:
            raise ValidationPlatformError("Sum of optimization weights must be positive.")

        job_id = str(uuid.uuid4())
        cfg = {
            "pop_size": pop_size,
            "max_iter": max_iter,
            "seed": seed,
            "max_images": max_images,
            "entropy_weight": entropy_weight / weight_sum,
            "contrast_weight": contrast_weight / weight_sum,
            "edge_weight": edge_weight / weight_sum,
        }
        job = ResearchAndOptimizationRepository.create_optimization_job(
            db,
            job_id=job_id,
            user_id=user.id,
            algorithm=algorithm,
            status="queued",
            config_json=cfg,
        )
        db.commit()
        db.refresh(job)

        if run_inline:
            execute_optimization_job(
                job_id=job.job_id,
                session_factory=self.session_factory,
                settings=self.settings,
            )
            db.expire_all()
            return ResearchAndOptimizationRepository.get_optimization_job(db, job.job_id) or job

        if self.settings.optimization_use_celery and self.settings.celery_broker_url:
            from backend.app.workers.tasks import run_optimization_celery_task

            async_res = run_optimization_celery_task.delay(job.job_id)
            job.celery_task_id = str(async_res.id)
            db.commit()
            return job

        self._executor.submit(
            execute_optimization_job,
            job_id=job.job_id,
            session_factory=self.session_factory,
            settings=self.settings,
        )
        return job

    @staticmethod
    def get_job_for_actor(db: Session, *, job_id: str, actor: User, is_admin: bool = False) -> OptimizationJob:
        job = ResearchAndOptimizationRepository.get_optimization_job(db, job_id)
        if job is None:
            raise NotFoundError(f"Optimization job '{job_id}' not found.")
        if job.user_id != actor.id and not is_admin:
            raise AuthorizationError("You do not have access to this optimization job.")
        return job

    @staticmethod
    def cancel_job(db: Session, *, job_id: str, actor: User, is_admin: bool = False) -> OptimizationJob:
        job = OptimizationPlatformService.get_job_for_actor(db, job_id=job_id, actor=actor, is_admin=is_admin)
        if job.status in ("completed", "failed", "cancelled"):
            return job
        job.cancel_requested = True
        if job.status == "queued":
            job.status = "cancelled"
            job.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(job)
        return job
