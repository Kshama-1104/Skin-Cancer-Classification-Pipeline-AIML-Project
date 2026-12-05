"""Model registry availability, verified checkpoint inference, and upload validation tests."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select

from backend.app.models.entities import PredictionRequest
from backend.tests.conftest import make_png_bytes, register_and_login


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_LESION = REPO_ROOT / "skin cancer checker" / "1.png"


def test_model_registry_exposes_verified_and_honest_unavailable_statuses(platform_env) -> None:
    client, _, _, _ = platform_env
    auth = register_and_login(client, email="models@example.org")
    headers = auth["headers"]

    # Default listing returns ONLY verified available models
    avail_resp = client.get("/api/v1/models", headers=headers)
    assert avail_resp.status_code == 200
    avail_ids = {m["model_id"] for m in avail_resp.json()}
    assert "mobilenet_v3_large_vit8788" in avail_ids
    assert "keras_mobilenetv3_sgd" not in avail_ids
    assert "meta_vit_14class_37k" not in avail_ids

    # Optional include_unavailable=true reveals missing/incompatible models transparently
    all_resp = client.get("/api/v1/models?include_unavailable=true", headers=headers)
    assert all_resp.status_code == 200
    all_map = {m["model_id"]: m for m in all_resp.json()}
    assert all_map["mobilenet_v3_large_vit8788"]["availability_status"] == "available"
    assert all_map["keras_mobilenetv3_sgd"]["availability_status"] == "unavailable"
    assert all_map["meta_vit_14class_37k"]["availability_status"] == "unavailable"

    status_ok = client.get("/api/v1/models/mobilenet_v3_large_vit8788/status", headers=headers)
    assert status_ok.status_code == 200
    assert status_ok.json()["runtime_ready"] is True

    status_keras = client.get("/api/v1/models/keras_mobilenetv3_sgd/status", headers=headers)
    assert status_keras.status_code == 200
    assert status_keras.json()["availability_status"] == "unavailable"


def test_real_classification_and_upload_validation(platform_env) -> None:
    client, app, _, _ = platform_env
    auth = register_and_login(client, email="infer@example.org")
    headers = auth["headers"]

    # Real inference on repository verified MobileNetV3-Large checkpoint using skin cancer checker/1.png
    with open(SAMPLE_LESION, "rb") as f:
        resp = client.post(
            "/api/v1/predictions/classify",
            headers=headers,
            files={"image": ("1.png", f, "image/png")},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model_id"] == "mobilenet_v3_large_vit8788"
    assert body["predicted_class"] in ("benign", "malignant")
    assert abs(sum(body["class_probabilities"].values()) - 1.0) < 1e-4
    assert "NOT medical diagnoses" in body["research_disclaimer"]

    # Verify PredictionRequest saved metadata without raw image bytes
    with app.state.session_factory() as db:
        pred_row = db.scalar(select(PredictionRequest).where(PredictionRequest.request_id == body["request_id"]))
        assert pred_row is not None
        assert len(pred_row.image_sha256) == 64

    # Unavailable model fails closed with HTTP 503 (never fabricates predictions)
    unavail = client.post(
        "/api/v1/predictions/classify",
        headers=headers,
        data={"model_id": "meta_vit_14class_37k"},
        files={"image": ("lesion.png", make_png_bytes(), "image/png")},
    )
    assert unavail.status_code == 503

    # Corrupt image rejected with HTTP 422
    corrupt = client.post(
        "/api/v1/predictions/classify",
        headers=headers,
        files={"image": ("bad.png", b"not-a-valid-png", "image/png")},
    )
    assert corrupt.status_code == 422

    # Disallowed extension rejected with HTTP 422
    bad_ext = client.post(
        "/api/v1/predictions/classify",
        headers=headers,
        files={"image": ("payload.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 422

    # Tiny dimensions rejected
    tiny = client.post(
        "/api/v1/predictions/classify",
        headers=headers,
        files={"image": ("tiny.png", make_png_bytes(4, 4), "image/png")},
    )
    assert tiny.status_code == 422

    # Oversized upload rejected with HTTP 413
    oversized = client.post(
        "/api/v1/predictions/classify",
        headers=headers,
        files={"image": ("huge.png", b"A" * (1024 * 1024 + 32), "image/png")},
    )
    assert oversized.status_code == 413
