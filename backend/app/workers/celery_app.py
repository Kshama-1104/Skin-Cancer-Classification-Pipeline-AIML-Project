"""Celery application configuration backed by Redis broker and result backend."""

from __future__ import annotations

from celery import Celery

from backend.app.core.config import get_settings


def make_celery_app() -> Celery:
    settings = get_settings()
    broker = settings.celery_broker_url or settings.redis_url or "redis://localhost:6379/1"
    backend = settings.celery_result_backend or settings.redis_url or "redis://localhost:6379/2"
    app = Celery("skin_cancer_platform", broker=broker, backend=backend)
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_track_started=True,
        worker_prefetch_multiplier=1,
    )
    return app


celery_app = make_celery_app()
