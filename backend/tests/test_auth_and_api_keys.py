"""Authentication, Argon2id hashing, token revocation, and API key lifecycle tests."""

from __future__ import annotations

from sqlalchemy import select

from backend.app.models.entities import APIKey, User
from backend.tests.conftest import register_and_login


def test_registration_login_logout_refresh_verify_and_reset(platform_env) -> None:
    client, app, _, _ = platform_env

    # Admin role cannot be self-assigned during public registration
    bad_role = client.post(
        "/api/v1/auth/register",
        json={"email": "hacker@example.org", "password": "StrongPass!2026", "full_name": "X", "role": "admin"},
    )
    assert bad_role.status_code == 422

    # Unauthenticated private route rejected cleanly
    assert client.get("/api/v1/users/me").status_code == 401

    auth = register_and_login(client, email="dev1@example.org", role="developer")
    headers = auth["headers"]

    # Password stored as Argon2id hash (never plaintext)
    with app.state.session_factory() as db:
        user_row = db.scalar(select(User).where(User.email == "dev1@example.org"))
        assert user_row is not None
        assert user_row.password_hash.startswith("$argon2")
        assert "StrongPass!2026" not in user_row.password_hash

    # Email verification request & confirmation
    verif_req = client.post("/api/v1/auth/verify-email/request", headers=headers)
    assert verif_req.status_code == 200
    raw_verif = verif_req.json()["verification_token"]
    verif_conf = client.post("/api/v1/auth/verify-email/confirm", json={"token": raw_verif})
    assert verif_conf.status_code == 200
    assert verif_conf.json()["is_verified"] is True

    # Refresh token rotation revokes old refresh JTI
    ref_resp = client.post("/api/v1/auth/refresh", json={"refresh_token": auth["refresh_token"]})
    assert ref_resp.status_code == 200
    rotated = ref_resp.json()
    reused_old = client.post("/api/v1/auth/refresh", json={"refresh_token": auth["refresh_token"]})
    assert reused_old.status_code == 401

    # Logout revokes active access + refresh token
    new_headers = {"Authorization": f"Bearer {rotated['access_token']}"}
    out_resp = client.post(
        "/api/v1/auth/logout",
        headers=new_headers,
        json={"refresh_token": rotated["refresh_token"]},
    )
    assert out_resp.status_code == 200
    assert client.get("/api/v1/users/me", headers=new_headers).status_code == 401

    # Password reset flow
    reset_req = client.post("/api/v1/auth/password-reset/request", json={"email": "dev1@example.org"})
    assert reset_req.status_code == 200
    reset_tok = reset_req.json()["verification_token"]
    reset_conf = client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"token": reset_tok, "new_password": "EvenStronger!99"},
    )
    assert reset_conf.status_code == 200
    old_pw = client.post("/api/v1/auth/login", json={"email": "dev1@example.org", "password": "StrongPass!2026"})
    assert old_pw.status_code == 401
    new_pw = client.post("/api/v1/auth/login", json={"email": "dev1@example.org", "password": "EvenStronger!99"})
    assert new_pw.status_code == 200


def test_api_key_generation_auth_rotation_and_revocation(platform_env) -> None:
    client, app, _, _ = platform_env
    auth = register_and_login(client, email="keys@example.org", role="developer")
    jwt_headers = auth["headers"]

    created = client.post("/api/v1/api-keys", headers=jwt_headers, json={"name": "cli-client", "expires_in_days": 30})
    assert created.status_code == 201
    key_payload = created.json()
    raw_key = key_payload["api_key"]
    assert raw_key.startswith("skc_live_")
    assert "." in raw_key

    # Listing keys never leaks the full secret
    listing = client.get("/api/v1/api-keys", headers=jwt_headers)
    assert listing.status_code == 200
    assert len(listing.json()) == 1
    assert "api_key" not in listing.json()[0]
    assert listing.json()[0]["key_prefix"] == key_payload["key_prefix"]

    # Database persists HMAC hash, never plaintext key
    with app.state.session_factory() as db:
        row = db.scalar(select(APIKey).where(APIKey.public_id == key_payload["id"]))
        assert row is not None
        assert row.key_hash != raw_key

    # Authenticate protected routes using Authorization: Bearer <API_KEY>
    api_headers = {"Authorization": f"Bearer {raw_key}"}
    me = client.get("/api/v1/users/me", headers=api_headers)
    assert me.status_code == 200
    assert me.json()["email"] == "keys@example.org"

    # Key rotation revokes old key and issues replacement secret once
    rotated = client.post(f"/api/v1/api-keys/{key_payload['id']}/rotate", headers=jwt_headers)
    assert rotated.status_code == 200
    new_raw = rotated.json()["api_key"]
    assert new_raw != raw_key
    assert client.get("/api/v1/users/me", headers=api_headers).status_code == 401
    assert client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {new_raw}"}).status_code == 200

    # Immediate revocation blocks access
    revoked = client.delete(f"/api/v1/api-keys/{rotated.json()['id']}", headers=jwt_headers)
    assert revoked.status_code == 200
    assert revoked.json()["is_active"] is False
    assert client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {new_raw}"}).status_code == 401
