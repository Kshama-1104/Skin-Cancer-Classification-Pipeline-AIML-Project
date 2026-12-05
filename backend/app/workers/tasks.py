"""Celery tasks delegating to backend optimization and research workers."""

from __future__ import annotations

from backend.app.core.config import get_settings
from backend.app.database.base import init_database
from backend.app.services.optimization.service import execute_optimization_job
from backend.app.workers.celery_app import celery_app


@celery_app.task(name="skin_cancer_platform.run_optimization_job")
def run_optimization_celery_task(job_id: str) -> str:
    settings = get_settings()
    _, session_factory = init_database(settings)
    execute_optimization_job(
        job_id=job_id,
        session_factory=session_factory,
        settings=settings,
    )
    return job_id
