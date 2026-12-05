"""Pytest test configuration, isolated SQLite database, and role/auth test helpers."""

from __future__ import annotations

import io
from pathlib import Path
import secrets
import sys
from typing import Dict

from fastapi.testclient import TestClient
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.repositories.platform_repos import SubscriptionRepository, UserRepository


@pytest.fixture()
def platform_env(tmp_path: Path):
    """Build an isolated FastAPI TestClient backed by a fresh SQLite DB and seeded defaults."""
    db_file = tmp_path / "platform_test.db"
    artifacts_dir = tmp_path / "artifacts"
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
        jwt_secret_key=secrets.token_urlsafe(32),
        api_key_pepper=secrets.token_urlsafe(32),
        payment_webhook_secret=secrets.token_urlsafe(32),
        repo_root=REPO_ROOT,
        artifact_storage_dir=artifacts_dir,
        redis_url=None,
        optimization_use_celery=False,
        max_upload_bytes=1024 * 1024,  # 1 MB cap in tests to exercise 413 cleanly
        rate_limit_enabled=True,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as client:
        yield client, app, settings, db_file


def register_and_login(
    client: TestClient,
    *,
    email: str,
    password: str = "StrongPass!2026",
    full_name: str = "Test User",
    role: str = "developer",
) -> Dict[str, object]:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": full_name, "role": role},
    )
    assert reg.status_code == 201, reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text
    tokens = login.json()
    return {
        "user": reg.json(),
        "access_token": tokens["access_token"],
        "refresh_token": tokens["refresh_token"],
        "headers": {"Authorization": f"Bearer {tokens['access_token']}"},
    }


def promote_user_role_and_plan(app, *, email: str, role_name: str = "admin", plan_code: str = "ENTERPRISE") -> None:
    """Promote an account directly inside DB fixture for privileged RBAC tests."""
    with app.state.session_factory() as db:
        user = UserRepository.get_by_email(db, email)
        assert user is not None
        role = UserRepository.get_role_by_name(db, role_name)
        assert role is not None
        user.role_id = role.id
        plan = SubscriptionRepository.get_plan_by_code(db, plan_code)
        assert plan is not None
        SubscriptionRepository.assign_plan(db, user_id=user.id, plan=plan)
        db.commit()


def make_png_bytes(width: int = 48, height: int = 48, color: tuple[int, int, int] = (180, 90, 85)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    img.save(buf, format="PNG")
    return buf.getvalue()
