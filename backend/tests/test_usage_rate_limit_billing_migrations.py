"""Usage tracking, rate limiting (429 + Retry-After), quotas, billing webhooks, Alembic & security tests."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import sys

from backend.tests.conftest import REPO_ROOT, promote_user_role_and_plan, register_and_login


def test_usage_rate_limiting_quotas_and_headers(platform_env) -> None:
    client, app, _, _ = platform_env
    auth = register_and_login(client, email="ratelimit@example.org", role="developer")
    headers = auth["headers"]

    # Check standard rate-limit and OWASP security headers on normal request
    r1 = client.get("/api/v1/users/me", headers=headers)
    assert r1.status_code == 200
    assert "X-RateLimit-Limit" in r1.headers
    assert "X-RateLimit-Remaining" in r1.headers
    assert "X-RateLimit-Reset" in r1.headers
    assert r1.headers.get("X-Content-Type-Options") == "nosniff"
    assert r1.headers.get("X-Frame-Options") == "DENY"
    assert "X-Request-ID" in r1.headers

    # Trigger rate limit explicitly by lowering FREE plan minute cap temporarily via admin
    admin = register_and_login(client, email="quota_admin@example.org", role="developer")
    promote_user_role_and_plan(app, email="quota_admin@example.org", role_name="admin", plan_code="ENTERPRISE")
    client.patch("/api/v1/admin/plans/FREE", headers=admin["headers"], json={"rate_limit_per_minute": 3})

    client.get("/api/v1/models", headers=headers)
    client.get("/api/v1/models", headers=headers)
    rl_exceeded = client.get("/api/v1/models", headers=headers)
    assert rl_exceeded.status_code == 429
    assert "Retry-After" in rl_exceeded.headers

    # Reset minute limiter and test monthly quota ceiling
    app.state.rate_limiter.reset_in_memory()
    client.patch(
        "/api/v1/admin/plans/FREE",
        headers=admin["headers"],
        json={"rate_limit_per_minute": 100, "monthly_request_limit": 2},
    )
    quota_exceeded = client.get("/api/v1/models", headers=headers)
    assert quota_exceeded.status_code == 429

    # Restore limits and confirm usage summary accurately recorded telemetry
    client.patch(
        "/api/v1/admin/plans/FREE",
        headers=admin["headers"],
        json={"rate_limit_per_minute": 100, "monthly_request_limit": 500},
    )
    usage = client.get("/api/v1/usage/summary", headers=headers)
    assert usage.status_code == 200
    assert usage.json()["total_requests"] >= 3


def test_subscription_checkout_intent_and_hmac_webhook_verification(platform_env) -> None:
    client, _, settings, _ = platform_env
    auth = register_and_login(client, email="billing@example.org", role="developer")
    headers = auth["headers"]

    plans = client.get("/api/v1/subscriptions/plans")
    assert plans.status_code == 200
    assert {p["code"] for p in plans.json()} == {"FREE", "DEVELOPER", "RESEARCH", "ENTERPRISE"}

    # Client checkout intent stays pending and NEVER upgrades subscription on its own
    intent = client.post(
        "/api/v1/subscriptions/checkout-intent",
        headers=headers,
        json={"target_plan_code": "DEVELOPER", "provider": "stripe"},
    )
    assert intent.status_code == 201
    invoice_id = intent.json()["invoice_id"]
    assert intent.json()["status"] == "pending"

    current = client.get("/api/v1/subscriptions/current", headers=headers)
    assert current.json()["plan_code"] == "FREE"

    payload_bytes = json.dumps({"event_id": "evt_test_001", "invoice_id": invoice_id, "status": "paid"}).encode("utf-8")

    # Invalid signature must be rejected cleanly
    forged = client.post(
        "/api/v1/subscriptions/webhooks/stripe",
        content=payload_bytes,
        headers={"Content-Type": "application/json", "X-Webhook-Signature": "sha256=deadbeef"},
    )
    assert forged.status_code == 401

    # Valid HMAC-SHA256 webhook verifies and activates target plan
    sig = hmac.new(settings.payment_webhook_secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    verified = client.post(
        "/api/v1/subscriptions/webhooks/stripe",
        content=payload_bytes,
        headers={"Content-Type": "application/json", "X-Webhook-Signature": f"sha256={sig}"},
    )
    assert verified.status_code == 200
    assert verified.json()["status"] == "paid"
    assert verified.json()["verified_signature"] is True

    upgraded = client.get("/api/v1/subscriptions/current", headers=headers)
    assert upgraded.json()["plan_code"] == "DEVELOPER"

    history = client.get("/api/v1/subscriptions/billing-history", headers=headers)
    assert history.status_code == 200
    assert len(history.json()) == 1


def test_openapi_docs_and_alembic_upgrade_downgrade(platform_env, tmp_path) -> None:
    client, _, _, _ = platform_env
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200

    # Verify Alembic upgrade -> downgrade base -> upgrade head cleanly on fresh DB
    mig_db = tmp_path / "mig_roundtrip.db"
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{mig_db.as_posix()}"
    backend_dir = REPO_ROOT / "backend"
    for cmd in (["upgrade", "head"], ["downgrade", "base"], ["upgrade", "head"]):
        proc = subprocess.run(
            [sys.executable, "-m", "alembic", *cmd],
            cwd=str(backend_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
