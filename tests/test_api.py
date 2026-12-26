"""Pytest suite for fraud_detection FastAPI service, lifespan, and idempotency.

Self-contained with synthetic data in tmp_path so it runs cleanly in CI without
requiring DVC-tracked datasets or pre-built model artifacts.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from fraud_detection import api as api_module
from fraud_detection.api import create_app
from fraud_detection.idempotency import IdempotencyStore, compute_request_hash
from fraud_detection.model import build_model

FEATURE_COLS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], Any]:
    """Minimal zero-dependency ASGI caller for FastAPI."""
    body_bytes = b""
    raw_headers: list[tuple[bytes, bytes]] = []
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
        raw_headers.append((b"content-type", b"application/json"))
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for hk, hv in message.get("headers", []):
                resp_headers[hk.decode("latin-1").lower()] = hv.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    raw = b"".join(chunks).decode("utf-8")
    content_type = resp_headers.get("content-type", "")
    if raw and "application/json" in content_type:
        parsed: Any = json.loads(raw)
    else:
        parsed = raw or None
    return status_code, resp_headers, parsed


@pytest.fixture()
def synthetic_project(tmp_path: Path) -> dict[str, Any]:
    """Create a self-contained fraud_detection project tree inside tmp_path."""
    rng = np.random.default_rng(42)
    n_legit = 120
    n_fraud = 40

    legit_x = rng.normal(loc=0.0, scale=0.4, size=(n_legit, len(FEATURE_COLS)))
    fraud_x = rng.normal(loc=3.0, scale=0.4, size=(n_fraud, len(FEATURE_COLS)))
    # Ensure non-negative Time & Amount
    legit_x[:, 0] = np.abs(legit_x[:, 0]) * 100.0
    fraud_x[:, 0] = np.abs(fraud_x[:, 0]) * 100.0
    legit_x[:, -1] = np.abs(legit_x[:, -1]) * 50.0 + 1.0
    fraud_x[:, -1] = np.abs(fraud_x[:, -1]) * 50.0 + 200.0

    X = np.vstack([legit_x, fraud_x])
    y = np.array([0.0] * n_legit + [1.0] * n_fraud)

    train_df = pd.DataFrame(X, columns=FEATURE_COLS)
    train_df["Class"] = y

    test_df = pd.DataFrame(X[:10], columns=FEATURE_COLS)

    data_dir = tmp_path / "data" / "raw"
    cfg_dir = tmp_path / "configs"
    models_dir = tmp_path / "models"
    data_dir.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    train_df.to_csv(data_dir / "fraud_train.csv", index=False)
    test_df.to_csv(data_dir / "fraud_test.csv", index=False)

    cfg = {
        "tracking": {"enabled": False, "experiment": "fraud-detection-test"},
        "data": {
            "train_path": "data/raw/fraud_train.csv",
            "test_path": "data/raw/fraud_test.csv",
            "target_column": "Class",
            "val_size": 0.25,
            "random_state": 42,
            "stratify": True,
        },
        "preprocessing": {
            "outlier_removal": {"enabled": True, "iqr_multiplier": 2.5, "scope": "train_only"},
            "scaling": {"enabled": False},
        },
        "model": {"type": "svc", "params": {"C": 1.0, "kernel": "linear"}},
    }
    (cfg_dir / "train.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    pipeline = build_model(cfg["model"], scaling_enabled=False)
    pipeline.fit(train_df[FEATURE_COLS], train_df["Class"])
    model_path = models_dir / "model.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": FEATURE_COLS,
            "target_column": "Class",
            "config": cfg,
        },
        model_path,
    )

    sample_row = {c: float(test_df.iloc[0][c]) for c in FEATURE_COLS}
    sample_batch = [{c: float(test_df.iloc[i][c]) for c in FEATURE_COLS} for i in range(5)]

    return {
        "root": tmp_path,
        "model_path": model_path,
        "db_path": tmp_path / "reports" / "idempotency.db",
        "runs_dir": tmp_path / "reports" / "runs",
        "sample_row": sample_row,
        "sample_batch": sample_batch,
    }


def test_lifespan_health_ready_and_stale_lock_recovery(synthetic_project: dict[str, Any]) -> None:
    async def _run() -> None:
        pre_store = IdempotencyStore(synthetic_project["db_path"])
        pre_store.begin("stale-crash-key", "POST /pipeline/run", "deadbeef")
        pre_store.begin("active-other-worker-key", "POST /pipeline/run", "cafebabe")
        with pre_store._connect() as conn:
            conn.execute(
                "UPDATE idempotency_records SET updated_at = '2020-01-01T00:00:00+00:00' "
                "WHERE idempotency_key = 'stale-crash-key'"
            )

        app = create_app(
            model_path=synthetic_project["model_path"],
            idempotency_db_path=synthetic_project["db_path"],
            runs_dir=synthetic_project["runs_dir"],
            project_root=synthetic_project["root"],
        )

        async with app.router.lifespan_context(app):
            assert app.state.idem_store.get("stale-crash-key") is None
            assert app.state.idem_store.get("active-other-worker-key")["state"] == "in_progress"
            app.state.idem_store.abort("active-other-worker-key")

            code, _, body = await _asgi_request(app, "GET", "/health")
            assert code == 200 and body == {"status": "ok"}

            code, _, body = await _asgi_request(app, "GET", "/ready")
            assert code == 200
            assert body["status"] == "ready"
            assert body["num_features"] == 30
            assert "uptime_seconds" in body

        assert app.state.model_state.is_loaded() is False

    asyncio.run(_run())


def test_predict_and_batch_idempotency(synthetic_project: dict[str, Any]) -> None:
    async def _run() -> None:
        app = create_app(
            model_path=synthetic_project["model_path"],
            idempotency_db_path=synthetic_project["db_path"],
            runs_dir=synthetic_project["runs_dir"],
            project_root=synthetic_project["root"],
        )
        sample_row = synthetic_project["sample_row"]
        sample_batch = synthetic_project["sample_batch"]

        async with app.router.lifespan_context(app):
            c1, h1, b1 = await _asgi_request(
                app,
                "POST",
                "/predict",
                json_body=sample_row,
                headers={"Idempotency-Key": "pred-001"},
            )
            assert c1 == 200 and b1["replayed"] is False
            assert h1.get("x-idempotency-replayed") == "false"

            c2, h2, b2 = await _asgi_request(
                app,
                "POST",
                "/predict",
                json_body=sample_row,
                headers={"Idempotency-Key": "pred-001"},
            )
            assert c2 == 200 and b2["replayed"] is True
            assert h2.get("x-idempotency-replayed") == "true"
            assert b2["prediction"] == b1["prediction"]
            assert b2["decision_score"] == b1["decision_score"]

            modified = dict(sample_row, Amount=sample_row["Amount"] + 100.0)
            c3, _, _ = await _asgi_request(
                app,
                "POST",
                "/predict",
                json_body=modified,
                headers={"Idempotency-Key": "pred-001"},
            )
            assert c3 == 409

            bc1, bh1, bb1 = await _asgi_request(
                app,
                "POST",
                "/predict/batch",
                json_body={"transactions": sample_batch},
                headers={"Idempotency-Key": "batch-001"},
            )
            assert bc1 == 200 and bb1["count"] == 5 and bh1.get("x-idempotency-replayed") == "false"

            bc2, bh2, bb2 = await _asgi_request(
                app,
                "POST",
                "/predict/batch",
                json_body={"transactions": sample_batch},
                headers={"Idempotency-Key": "batch-001"},
            )
            assert (
                bc2 == 200
                and bb2["replayed"] is True
                and bh2.get("x-idempotency-replayed") == "true"
            )

    asyncio.run(_run())


def test_pipeline_run_executes_once_and_preserves_idempotency(
    synthetic_project: dict[str, Any],
) -> None:
    async def _run() -> None:
        app = create_app(
            model_path=synthetic_project["model_path"],
            idempotency_db_path=synthetic_project["db_path"],
            runs_dir=synthetic_project["runs_dir"],
            project_root=synthetic_project["root"],
        )

        async with app.router.lifespan_context(app):
            code_missing, _, _ = await _asgi_request(app, "POST", "/pipeline/run", json_body={})
            assert code_missing == 422

            train_calls = 0
            orig_cmd_train = api_module.cmd_train

            def _counting_cmd_train(*args: Any, **kwargs: Any) -> None:
                nonlocal train_calls
                train_calls += 1
                orig_cmd_train(*args, **kwargs)

            req_payload = {
                "config_path": "configs/train.yaml",
                "min_recall_fraud": 0.70,
                "min_f1_fraud": 0.70,
                "promote_to_live_model": True,
            }

            with patch.object(api_module, "cmd_train", side_effect=_counting_cmd_train):
                c1, h1, b1 = await _asgi_request(
                    app,
                    "POST",
                    "/pipeline/run",
                    json_body=req_payload,
                    headers={"Idempotency-Key": "pipe-run-001"},
                )
                assert c1 == 200, b1
                assert b1["replayed"] is False
                assert h1.get("x-idempotency-replayed") == "false"
                assert b1["quality_gate_passed"] is True
                assert b1["promoted"] is True
                assert [s["stage"] for s in b1["stages"]] == [
                    "validate",
                    "preprocess",
                    "train",
                    "evaluate",
                    "quality_gate",
                    "predict",
                ]
                assert all(s["status"] == "completed" for s in b1["stages"])
                assert train_calls == 1

                c2, h2, b2 = await _asgi_request(
                    app,
                    "POST",
                    "/pipeline/run",
                    json_body=req_payload,
                    headers={"Idempotency-Key": "pipe-run-001"},
                )
                assert c2 == 200
                assert b2["replayed"] is True
                assert h2.get("x-idempotency-replayed") == "true"
                assert b2["run_key"] == b1["run_key"]
                assert b2["metrics"] == b1["metrics"]
                assert train_calls == 1

                c3, _, _ = await _asgi_request(
                    app,
                    "POST",
                    "/pipeline/run",
                    json_body=dict(req_payload, min_f1_fraud=0.85),
                    headers={"Idempotency-Key": "pipe-run-001"},
                )
                assert c3 == 409
                assert train_calls == 1

            g_code, _, g_body = await _asgi_request(app, "GET", "/pipeline/runs/pipe-run-001")
            assert g_code == 200 and g_body["state"] == "completed"

            # Concurrent in-progress duplicate key -> 409 Conflict
            in_flight_payload = dict(req_payload, promote_to_live_model=False)
            in_flight_hash = compute_request_hash("POST /pipeline/run", in_flight_payload)
            decision = app.state.idem_store.begin(
                "pipe-inflight-001", "POST /pipeline/run", in_flight_hash
            )
            assert decision.action == "execute"
            c_inflight, _, _ = await _asgi_request(
                app,
                "POST",
                "/pipeline/run",
                json_body=in_flight_payload,
                headers={"Idempotency-Key": "pipe-inflight-001"},
            )
            assert c_inflight == 409
            app.state.idem_store.abort("pipe-inflight-001")

            # Quality gate rejection skips predict & promotion
            r_code, _, r_body = await _asgi_request(
                app,
                "POST",
                "/pipeline/run",
                json_body={
                    "config_path": "configs/train.yaml",
                    "min_recall_fraud": 1.0,
                    "min_f1_fraud": 1.0,
                    "promote_to_live_model": True,
                },
                headers={"Idempotency-Key": "pipe-reject-001"},
            )
            assert r_code == 200
            if not r_body["quality_gate_passed"]:
                assert r_body["promoted"] is False
                assert r_body["stages"][-1]["status"] == "skipped"

    asyncio.run(_run())


def test_prometheus_metrics_and_low_cardinality(synthetic_project: dict[str, Any]) -> None:
    from fraud_detection.metrics import IN_FLIGHT, PREDICTION_PROBABILITY

    async def _run() -> None:
        app = create_app(
            model_path=synthetic_project["model_path"],
            idempotency_db_path=synthetic_project["db_path"],
            runs_dir=synthetic_project["runs_dir"],
            project_root=synthetic_project["root"],
        )
        sample_row = synthetic_project["sample_row"]
        sample_batch = synthetic_project["sample_batch"]

        before_prob_count = next(
            (
                s.value
                for m in PREDICTION_PROBABILITY.collect()
                for s in m.samples
                if s.name == "fraud_api_prediction_probability_count"
                and s.labels.get("model_version") == "local"
            ),
            0.0,
        )

        async with app.router.lifespan_context(app):
            c_health, _, _ = await _asgi_request(app, "GET", "/health")
            assert c_health == 200

            c_pred, _, _ = await _asgi_request(
                app,
                "POST",
                "/predict",
                json_body=sample_row,
                headers={"Idempotency-Key": "metrics-pred-1"},
            )
            assert c_pred == 200

            # Idempotent replay should not observe prediction probability twice.
            c_replay, _, _ = await _asgi_request(
                app,
                "POST",
                "/predict",
                json_body=sample_row,
                headers={"Idempotency-Key": "metrics-pred-1"},
            )
            assert c_replay == 200

            c_batch, _, _ = await _asgi_request(
                app,
                "POST",
                "/predict/batch",
                json_body={"transactions": sample_batch},
            )
            assert c_batch == 200

            # High-cardinality path parameters must collapse to the route template.
            c_missing_run, _, _ = await _asgi_request(
                app, "GET", "/pipeline/runs/secret-unique-idem-key-99999"
            )
            assert c_missing_run == 404

            # Arbitrary unknown URLs must collapse to "unmatched".
            c_unknown, _, _ = await _asgi_request(app, "GET", "/never-existed-random-path-42")
            assert c_unknown == 404

            m_code, m_headers, m_body = await _asgi_request(app, "GET", "/metrics")
            assert m_code == 200
            assert "text/plain" in m_headers.get("content-type", "")
            assert isinstance(m_body, str)

            # All three metric types (Counter, Histogram, Gauge) are exposed.
            assert "fraud_api_requests_total{" in m_body
            assert "fraud_api_request_duration_seconds_bucket{" in m_body
            assert "fraud_api_requests_in_flight " in m_body
            assert "fraud_api_prediction_probability_bucket{" in m_body

            # Route templates & unmatched bucket prevent high-cardinality explosion.
            assert (
                'fraud_api_requests_total{endpoint="/pipeline/runs/{idempotency_key}",'
                'method="GET",status="404"}' in m_body
            )
            assert (
                'fraud_api_requests_total{endpoint="unmatched",method="GET",status="404"}' in m_body
            )
            assert "secret-unique-idem-key-99999" not in m_body
            assert "never-existed-random-path-42" not in m_body
            assert "metrics-pred-1" not in m_body

            # Gauge returns to 0 after requests finish; 1 single + 5 batch = 6 observations
            # (replayed /predict must not be double-counted).
            assert IN_FLIGHT._value.get() == 0.0
            after_prob_count = next(
                (
                    s.value
                    for m in PREDICTION_PROBABILITY.collect()
                    for s in m.samples
                    if s.name == "fraud_api_prediction_probability_count"
                    and s.labels.get("model_version") == "local"
                ),
                0.0,
            )
            assert after_prob_count - before_prob_count == 6.0

    asyncio.run(_run())
