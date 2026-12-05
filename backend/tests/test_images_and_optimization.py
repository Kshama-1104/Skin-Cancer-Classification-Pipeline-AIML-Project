"""Image preprocessing, 11-param enhancement, artifact scoping, and optimization job tests."""

from __future__ import annotations

import time

from backend.tests.conftest import make_png_bytes, promote_user_role_and_plan, register_and_login


def test_image_preprocessing_enhancement_and_owner_scoped_artifacts(platform_env) -> None:
    client, _, _, _ = platform_env
    u1 = register_and_login(client, email="img1@example.org")
    u2 = register_and_login(client, email="img2@example.org")

    methods = client.get("/api/v1/images/enhancement/methods", headers=u1["headers"])
    assert methods.status_code == 200
    assert methods.json()[0]["parameter_count"] == 11

    png = make_png_bytes(96, 64, color=(120, 75, 80))
    pp = client.post(
        "/api/v1/images/preprocess",
        headers=u1["headers"],
        data={"mode": "resize_crop", "image_size": "224", "resize_size": "256"},
        files={"image": ("sample.png", png, "image/png")},
    )
    assert pp.status_code == 200
    pp_json = pp.json()
    assert pp_json["output_tensor_shape"] == [3, 224, 224]

    # Owner can download artifact; second user cannot access u1's private artifact
    dl_ok = client.get(pp_json["download_url"], headers=u1["headers"])
    assert dl_ok.status_code == 200
    assert dl_ok.headers["content-type"].startswith("image/png")
    dl_other = client.get(pp_json["download_url"], headers=u2["headers"])
    assert dl_other.status_code == 404

    enh = client.post(
        "/api/v1/images/enhance",
        headers=u1["headers"],
        data={"clahe_prob": "0.8", "sharpen": "1.0", "contrast": "1.3"},
        files={"image": ("sample.png", png, "image/png")},
    )
    assert enh.status_code == 200
    enh_json = enh.json()
    assert "entropy" in enh_json["quality_metrics_after"]


def test_optimization_algorithms_background_jobs_and_cancellation(platform_env) -> None:
    client, app, _, _ = platform_env
    # Free tier developer is blocked from optimization endpoints cleanly
    free_dev = register_and_login(client, email="opt_free@example.org", role="developer")
    denied = client.get("/api/v1/optimization/algorithms", headers=free_dev["headers"])
    assert denied.status_code == 403

    res = register_and_login(client, email="opt_res@example.org", role="researcher")
    promote_user_role_and_plan(app, email="opt_res@example.org", role_name="researcher", plan_code="RESEARCH")
    headers = res["headers"]

    algos = client.get("/api/v1/optimization/algorithms", headers=headers)
    assert algos.status_code == 200
    algo_names = {a["algorithm"] for a in algos.json()}
    assert {"pso", "gwo", "woa", "ga", "hho", "hybrid_sequential", "hybrid_adaptive"}.issubset(algo_names)

    # Background worker execution (run_inline=false) + polling status + fetching results
    started = client.post(
        "/api/v1/optimization/run",
        headers=headers,
        json={"algorithm": "hybrid_adaptive", "pop_size": 4, "max_iter": 2, "max_images": 2, "run_inline": False},
    )
    assert started.status_code == 202
    job_id = started.json()["job_id"]

    final_status = None
    for _ in range(40):
        poll = client.get(f"/api/v1/optimization/jobs/{job_id}", headers=headers)
        assert poll.status_code == 200
        final_status = poll.json()["status"]
        if final_status in ("completed", "failed"):
            break
        time.sleep(0.15)
    assert final_status == "completed"

    res_resp = client.get(f"/api/v1/optimization/jobs/{job_id}/results", headers=headers)
    assert res_resp.status_code == 200
    body = res_resp.json()
    assert len(body["best_vector"]) == 11
    assert len(body["convergence_history"]) == 3
    assert body["eval_count"] == 12

    # Resource bounds reject abusive parameters cleanly
    too_big = client.post(
        "/api/v1/optimization/run",
        headers=headers,
        json={"algorithm": "pso", "pop_size": 100, "max_iter": 50},
    )
    assert too_big.status_code == 422

    # Inline job cancellation / cancel endpoint verification
    inline_run = client.post(
        "/api/v1/optimization/run",
        headers=headers,
        json={"algorithm": "pso", "pop_size": 4, "max_iter": 2, "max_images": 1, "run_inline": True},
    )
    assert inline_run.status_code == 202
    cancel_check = client.post(f"/api/v1/optimization/jobs/{inline_run.json()['job_id']}/cancel", headers=headers)
    assert cancel_check.status_code == 200
