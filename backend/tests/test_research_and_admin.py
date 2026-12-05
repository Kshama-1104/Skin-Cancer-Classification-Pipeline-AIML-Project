"""Research evaluation/comparison, admin RBAC controls, and audit log tests."""

from __future__ import annotations

from backend.tests.conftest import promote_user_role_and_plan, register_and_login


def test_research_evaluation_and_comparison_flow(platform_env) -> None:
    client, app, _, _ = platform_env

    # Developer on FREE plan cannot access research endpoints
    dev = register_and_login(client, email="res_denied@example.org", role="developer")
    assert client.get("/api/v1/research/metrics", headers=dev["headers"]).status_code == 403

    researcher = register_and_login(client, email="researcher@example.org", role="researcher")
    promote_user_role_and_plan(app, email="researcher@example.org", role_name="researcher", plan_code="RESEARCH")
    r_headers = researcher["headers"]

    e1 = client.post(
        "/api/v1/research/evaluate",
        headers=r_headers,
        json={
            "experiment_name": "mobilenet_binary_run_1",
            "dataset_name": "held_out_synthetic",
            "model_id": "mobilenet_v3_large_vit8788",
            "architecture": "mobilenet_v3_large_256",
            "classes": ["benign", "malignant"],
            "y_true": [0, 0, 1, 1],
            "y_prob": [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.4, 0.6]],
        },
    )
    assert e1.status_code == 201
    exp1 = e1.json()
    assert exp1["metrics"]["accuracy"] == 1.0
    assert exp1["metrics"]["roc_auc"] == 1.0

    e2 = client.post(
        "/api/v1/research/evaluate",
        headers=r_headers,
        json={
            "experiment_name": "baseline_run_2",
            "dataset_name": "held_out_synthetic",
            "classes": ["benign", "malignant"],
            "y_true": [0, 0, 1, 1],
            "y_prob": [[0.9, 0.1], [0.3, 0.7], [0.2, 0.8], [0.6, 0.4]],
        },
    )
    assert e2.status_code == 201
    exp2 = e2.json()
    assert exp2["metrics"]["accuracy"] == 0.5

    comp = client.post(
        "/api/v1/research/compare",
        headers=r_headers,
        json={"experiment_ids": [exp1["experiment_id"], exp2["experiment_id"]], "primary_metric": "accuracy"},
    )
    assert comp.status_code == 200
    assert comp.json()["best_experiment_id"] == exp1["experiment_id"]
    assert client.get("/api/v1/research/experiments", headers=r_headers).status_code == 200
    assert client.get(f"/api/v1/research/experiments/{exp1['experiment_id']}", headers=r_headers).status_code == 200
    assert client.get("/api/v1/research/metrics", headers=r_headers).status_code == 200


def test_admin_permissions_and_audit_logging(platform_env) -> None:
    client, app, _, _ = platform_env
    dev = register_and_login(client, email="plain_dev@example.org", role="developer")
    admin = register_and_login(client, email="admin@example.org", role="developer")
    promote_user_role_and_plan(app, email="admin@example.org", role_name="admin", plan_code="ENTERPRISE")

    # Non-admin strictly rejected with 403
    assert client.get("/api/v1/admin/users", headers=dev["headers"]).status_code == 403
    assert client.get("/api/v1/admin/analytics", headers=dev["headers"]).status_code == 403

    # Admin updates user plan, adjusts plan quotas, inspects analytics & audit logs
    upd_user = client.patch(
        f"/api/v1/admin/users/{dev['user']['id']}",
        headers=admin["headers"],
        json={"plan_code": "DEVELOPER", "role": "researcher"},
    )
    assert upd_user.status_code == 200
    assert upd_user.json()["subscription_plan"] == "DEVELOPER"
    assert upd_user.json()["role"] == "researcher"

    upd_plan = client.patch(
        "/api/v1/admin/plans/DEVELOPER",
        headers=admin["headers"],
        json={"monthly_request_limit": 15000},
    )
    assert upd_plan.status_code == 200
    assert upd_plan.json()["monthly_request_limit"] == 15000

    # Admin cannot mark an unverified checkpoint as available
    bad_model = client.patch(
        "/api/v1/admin/models/meta_vit_14class_37k",
        headers=admin["headers"],
        json={"availability_status": "available"},
    )
    assert bad_model.status_code == 422

    analytics = client.get("/api/v1/admin/analytics", headers=admin["headers"])
    assert analytics.status_code == 200
    assert analytics.json()["verified_available_models"] >= 1

    audits = client.get("/api/v1/admin/audit-logs", headers=admin["headers"])
    assert audits.status_code == 200
    actions = {a["action"] for a in audits.json()}
    assert "admin.user_updated" in actions
    assert "admin.plan_updated" in actions
    assert client.get("/api/v1/admin/health", headers=admin["headers"]).status_code == 200
    assert client.get("/api/v1/admin/jobs", headers=admin["headers"]).status_code == 200
    assert client.get("/api/v1/admin/usage", headers=admin["headers"]).status_code == 200

    # Registering a model with missing artifact registers transparently as unavailable
    reg_unavail = client.post(
        "/api/v1/admin/models",
        headers=admin["headers"],
        json={
            "model_id": "custom_missing_ckpt",
            "name": "Missing Custom Weights",
            "architecture": "custom_cnn",
            "class_labels": ["benign", "malignant"],
            "framework": "pytorch_state_dict",
            "checkpoint_path": "models/does_not_exist.pt",
        },
    )
    assert reg_unavail.status_code == 201
    assert reg_unavail.json()["availability_status"] == "unavailable"
    assert reg_unavail.json()["is_verified"] is False
