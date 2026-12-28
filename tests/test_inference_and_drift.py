"""Tests for async inference logging, version-aware data drift, and concept drift."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection.api import create_app
from fraud_detection.drift import (
    champion_reference,
    compute_psi,
    drift_report,
    evaluate_concept_drift,
    evaluate_data_drift,
    run_champion_drift_check,
    run_drift_check,
    summarize_evidently_snapshot,
)
from fraud_detection.inference_logs import InferenceLogger, record_of
from fraud_detection.metrics import INFERENCE_RECORDS
from fraud_detection.model import build_model
from fraud_detection.schema import FEATURE_COLUMNS


class FakeS3Client:
    """Minimal in-memory S3/MinIO client for testing uploads, reads, and drift monitoring."""

    def __init__(self, fail_puts: bool = False) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.fail_puts = fail_puts

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_: Any) -> None:
        if self.fail_puts:
            raise RuntimeError("simulated MinIO outage")
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(f"NoSuchKey: s3://{Bucket}/{Key}")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def get_paginator(self, name: str) -> Any:
        assert name == "list_objects_v2"
        objects = self.objects

        class _Paginator:
            def paginate(self, *, Bucket: str, Prefix: str = "") -> list[dict[str, Any]]:
                contents = [
                    {"Key": k} for (b, k) in sorted(objects) if b == Bucket and k.startswith(Prefix)
                ]
                return [{"Contents": contents}]

        return _Paginator()


def _counter_val(status: str) -> float:
    for metric in INFERENCE_RECORDS.collect():
        for sample in metric.samples:
            if (
                sample.name == "fraud_api_inference_records_total"
                and sample.labels.get("status") == status
            ):
                return float(sample.value)
    return 0.0


def test_inference_logger_batches_uploads_jsonl_and_tracks_outcomes() -> None:
    s3 = FakeS3Client()
    before_uploaded = _counter_val("uploaded")
    before_dropped = _counter_val("dropped")

    inf_logger = InferenceLogger(
        client=s3,
        bucket="inference-logs",
        pod="fraud-api-pod-a",
        batch_size=2,
        flush_interval_s=0.2,
        max_queue_size=2,
    )
    # Fill queue before worker starts to verify non-blocking drop behavior
    sample = {col: 0.0 for col in FEATURE_COLUMNS}
    inf_logger.write(record_of(sample, 0.12, False, "v2", order_id="ord-1"))
    inf_logger.write(record_of(sample, 0.87, True, "v2", order_id="ord-2"))
    inf_logger.write(record_of(sample, 0.45, False, "v2", order_id="ord-3-dropped"))

    assert _counter_val("dropped") - before_dropped == 1.0

    inf_logger.start()
    inf_logger.stop(timeout=5.0)

    assert _counter_val("uploaded") - before_uploaded == 2.0
    keys = [k for (b, k) in s3.objects if b == "inference-logs"]
    assert len(keys) == 1
    assert re.match(r"^predictions/date=\d{4}-\d{2}-\d{2}/fraud-api-pod-a-\d{12}\.jsonl$", keys[0])

    lines = s3.objects[("inference-logs", keys[0])].decode("utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert [r["order_id"] for r in parsed] == ["ord-1", "ord-2"]
    assert all(r["model_version"] == "v2" for r in parsed)


def test_inference_logger_counts_failed_uploads() -> None:
    s3 = FakeS3Client(fail_puts=True)
    before_failed = _counter_val("failed")
    inf_logger = InferenceLogger(client=s3, bucket="inference-logs", pod="pod-fail", batch_size=2)
    sample = {col: 0.0 for col in FEATURE_COLUMNS}
    inf_logger.write(record_of(sample, 0.2, False, "v1", order_id="ord-fail"))
    inf_logger.start()
    inf_logger.stop(timeout=5.0)

    assert _counter_val("failed") - before_failed == 1.0


def test_api_predict_logs_records_asynchronously_with_order_id(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(0.0, 0.3, (40, 30)), rng.normal(3.0, 0.3, (20, 30))])
    X[:, 0] = np.abs(X[:, 0]) * 10.0
    X[:, -1] = np.abs(X[:, -1]) * 20.0 + 1.0
    y = np.array([0] * 40 + [1] * 20)
    pipeline = build_model({"type": "svc", "params": {"C": 1.0, "kernel": "linear"}})
    pipeline.fit(pd.DataFrame(X, columns=FEATURE_COLUMNS), y)

    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": FEATURE_COLUMNS,
            "config": {"model": {"type": "svc"}},
        },
        model_path,
    )

    s3 = FakeS3Client()
    inf_logger = InferenceLogger(
        client=s3,
        bucket="inference-logs",
        pod="fraud-api-test-0",
        batch_size=10,
        flush_interval_s=0.2,
    )
    app = create_app(
        model_path=model_path,
        idempotency_db_path=tmp_path / "idem.db",
        runs_dir=tmp_path / "runs",
        project_root=tmp_path,
        inference_logger=inf_logger,
    )

    payload = {col: float(X[0, i]) for i, col in enumerate(FEATURE_COLUMNS)}
    payload["order_id"] = "ORD-2026-0001"

    async def _call() -> dict[str, Any]:
        body_bytes = json.dumps(payload).encode("utf-8")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/predict",
            "raw_path": b"/predict",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 9999),
            "server": ("testserver", 80),
        }
        sent = False
        chunks: list[bytes] = []

        async def recv() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        async with app.router.lifespan_context(app):
            await app(scope, recv, send)
        return json.loads(b"".join(chunks).decode("utf-8"))

    resp = asyncio.run(_call())
    assert resp["order_id"] == "ORD-2026-0001"

    # Lifespan shutdown must have flushed the queued record to MinIO
    keys = [k for (b, k) in s3.objects if b == "inference-logs"]
    assert len(keys) == 1
    logged = json.loads(s3.objects[("inference-logs", keys[0])].decode("utf-8").strip())
    assert logged["order_id"] == "ORD-2026-0001"
    assert logged["model_version"] == "local"
    assert "Amount" in logged and "fraud_probability" in logged


def test_drift_monitor_isolates_rolling_update_versions_and_joins_concept_drift() -> None:
    rng = np.random.default_rng(123)
    s3 = FakeS3Client()

    # Two concurrent model versions during a rolling update:
    # - version "1" trained on Amount ~ N(50, 5), live data matches -> NO data drift
    # - version "2" trained on Amount ~ N(100, 5), live data shifted to N(500, 5) -> DRIFT!
    ref_v1 = pd.DataFrame({"Amount": rng.normal(50.0, 5.0, 1000), "V1": rng.normal(0.0, 1.0, 1000)})
    ref_v2 = pd.DataFrame(
        {"Amount": rng.normal(100.0, 5.0, 1000), "V1": rng.normal(0.0, 1.0, 1000)}
    )
    s3.put_object(
        Bucket="orders-landing",
        Key="snapshots/model_version=1/train.csv",
        Body=ref_v1.to_csv(index=False).encode("utf-8"),
    )
    s3.put_object(
        Bucket="orders-landing",
        Key="snapshots/model_version=2/train.csv",
        Body=ref_v2.to_csv(index=False).encode("utf-8"),
    )

    live_records: list[dict[str, Any]] = []
    outcomes_rows: list[dict[str, Any]] = []
    # Version 1: 300 healthy live records + accurate predictions on 10 labeled orders
    for i in range(300):
        oid = f"v1-ord-{i}"
        actual = 1 if i < 5 else 0
        live_records.append(
            {
                "logged_at": "2026-12-27T12:00:00.000+00:00",
                "order_id": oid,
                "model_version": "1",
                "Amount": float(rng.normal(50.0, 5.0)),
                "V1": float(rng.normal(0.0, 1.0)),
                "fraud_probability": 0.9 if actual else 0.05,
                "prediction": actual,
                "is_fraud": bool(actual),
            }
        )
        if i < 10:
            outcomes_rows.append({"order_id": oid, "actual_is_fraud": actual})

    # Version 2: 300 severely shifted live records + concept drift (misses all frauds!)
    for i in range(300):
        oid = f"v2-ord-{i}"
        actual = 1 if i < 6 else 0
        live_records.append(
            {
                "logged_at": "2026-12-27T12:00:00.000+00:00",
                "order_id": oid,
                "model_version": "2",
                "Amount": float(rng.normal(500.0, 5.0)),
                "V1": float(rng.normal(0.0, 1.0)),
                "fraud_probability": 0.05,
                "prediction": 0,
                "is_fraud": False,
            }
        )
        if i < 10:
            outcomes_rows.append({"order_id": oid, "actual_is_fraud": actual})

    jsonl_body = "".join(json.dumps(r) + "\n" for r in live_records).encode("utf-8")
    s3.put_object(
        Bucket="inference-logs",
        Key="predictions/date=2026-12-27/pod-1-120000000000.jsonl",
        Body=jsonl_body,
    )
    s3.put_object(
        Bucket="orders-landing",
        Key="outcomes/date=2026-12-27/labels.csv",
        Body=pd.DataFrame(outcomes_rows).to_csv(index=False).encode("utf-8"),
    )

    summary = run_drift_check(s3, date="2026-12-27")

    assert summary["model_versions"] == ["1", "2"]
    assert summary["versions"]["1"]["reference_source"].endswith("model_version=1/train.csv")
    assert summary["versions"]["2"]["reference_source"].endswith("model_version=2/train.csv")

    # Version 1: healthy data + healthy concept metrics
    assert summary["versions"]["1"]["data_drift_status"] != "drift"
    assert summary["versions"]["1"]["concept_drift_status"] == "ok"
    assert summary["versions"]["1"]["matched_orders"] == 10

    # Version 2: severe Amount data drift + concept drift (0 recall on frauds)
    assert summary["versions"]["2"]["data_drift_status"] == "drift"
    assert "Amount" in summary["versions"]["2"]["drifted_features"]
    assert summary["versions"]["2"]["concept_drift_status"] == "drift"
    assert summary["versions"]["2"]["matched_orders"] == 10

    # Reports written ONLY under drift-reports/
    report_keys = [
        k for (b, k) in s3.objects if b == "inference-logs" and k.startswith("drift-reports/")
    ]
    assert len(report_keys) == 3  # v1 report + v2 report + summary


def test_psi_and_concept_drift_helpers() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 1.0, 500)
    same = rng.normal(0.0, 1.0, 500)
    shifted = rng.normal(4.0, 1.0, 500)

    assert compute_psi(base, same) < 0.1
    assert compute_psi(base, shifted) > 0.2

    dd = evaluate_data_drift(
        pd.DataFrame({"Amount": base}), pd.DataFrame({"Amount": shifted}), ["Amount"]
    )
    assert dd["overall_status"] == "drift"

    cd_empty = evaluate_concept_drift(pd.DataFrame(), pd.DataFrame())
    assert cd_empty["status"] == "insufficient_labels"


class _FakeMlflowClient:
    def __init__(self, version: str, run_id: str, tags: dict[str, str]) -> None:
        self._mv = SimpleNamespace(
            version=version, run_id=run_id, source="mlflow-artifacts:/1/model"
        )
        self._run = SimpleNamespace(data=SimpleNamespace(tags=tags))

    def get_model_version_by_alias(self, name: str, alias: str) -> Any:
        assert alias == "champion"
        return self._mv

    def get_run(self, run_id: str) -> Any:
        assert run_id == self._mv.run_id
        return self._run


def test_champion_reference_verifies_md5_and_rejects_tampered_snapshot() -> None:
    s3 = FakeS3Client()
    csv_bytes = (
        pd.DataFrame({"Amount": [10.0, 20.0], "V1": [0.1, -0.2]}).to_csv(index=False).encode()
    )
    expected_md5 = hashlib.md5(csv_bytes, usedforsecurity=False).hexdigest()
    s3.put_object(Bucket="orders-landing", Key="snapshots/fraud_train.csv", Body=csv_bytes)

    client = _FakeMlflowClient(
        version="3",
        run_id="run-abc",
        tags={"data_path": "data/raw/fraud_train.csv", "data_md5": expected_md5},
    )
    mv, key, ref_df = champion_reference(client, s3)
    assert mv.version == "3"
    assert key == "snapshots/fraud_train.csv"
    assert len(ref_df) == 2

    # Tampered snapshot must raise ValueError
    s3.put_object(Bucket="orders-landing", Key="snapshots/fraud_train.csv", Body=csv_bytes + b"\n")
    with pytest.raises(ValueError, match="not the file version 3 was trained on"):
        champion_reference(client, s3)


def test_champion_evidently_drift_check_no_drift_and_drifted(tmp_path: Path) -> None:
    import importlib.util

    if importlib.util.find_spec("evidently") is None:
        pytest.skip("optional 'monitor' extra (evidently) is not installed")

    rng = np.random.default_rng(99)
    n_ref = 300
    ref_x = rng.normal(0.0, 1.0, (n_ref, 30))
    ref_x[:, 0] = np.abs(ref_x[:, 0]) * 100.0
    ref_x[:, -1] = np.abs(ref_x[:, -1]) * 50.0 + 5.0
    y_ref = (ref_x[:, 1] > 1.8).astype(int)
    feat_cols = list(FEATURE_COLUMNS)
    ref_df = pd.DataFrame(ref_x, columns=feat_cols)
    ref_df["Class"] = y_ref

    pipeline = build_model({"type": "svc", "params": {"C": 1.0, "kernel": "linear"}})
    pipeline.fit(ref_df[feat_cols], y_ref)

    s3 = FakeS3Client()
    ref_bytes = ref_df.to_csv(index=False).encode("utf-8")
    ref_md5 = hashlib.md5(ref_bytes, usedforsecurity=False).hexdigest()
    s3.put_object(Bucket="orders-landing", Key="snapshots/train_v5.csv", Body=ref_bytes)

    mlflow_client = _FakeMlflowClient(
        version="5",
        run_id="run-v5",
        tags={"data_path": "data/raw/train_v5.csv", "data_md5": ref_md5},
    )

    # Case 1: Clean in-distribution sample + 5 old-version records -> NO alert
    clean = ref_df.sample(n=150, random_state=7)[feat_cols].reset_index(drop=True)
    clean_preds = pipeline.predict(clean)
    clean_scores = pipeline.decision_function(clean)
    clean_records = []
    for i, row in clean.iterrows():
        prob = round(
            1.0 / (1.0 + float(np.exp(-max(-500.0, min(500.0, float(clean_scores[i])))))), 6
        )
        clean_records.append(
            record_of(
                {c: float(row[c]) for c in FEATURE_COLUMNS},
                prob,
                bool(clean_preds[i] == 1),
                "5",
                order_id=f"c-{i}",
                prediction=int(clean_preds[i]),
            )
        )
    for i in range(5):
        old_rec = dict(clean_records[i])
        old_rec["model_version"] = "4"
        old_rec["Amount"] = 99999.0
        clean_records.append(old_rec)

    s3.put_object(
        Bucket="inference-logs",
        Key="predictions/date=2026-10-05/pod-a-120000000000.jsonl",
        Body="".join(json.dumps(r) + "\n" for r in clean_records).encode("utf-8"),
    )

    # Case 0: Below default 500-record minimum -> skipped cleanly with status=insufficient_data & alert=False
    insufficient_summary = run_champion_drift_check(
        mlflow_client,
        s3,
        day="2026-10-05",
        pipeline=pipeline,
        feature_columns=feat_cols,
        output_dir=tmp_path / "out_insufficient",
    )
    assert insufficient_summary["status"] == "insufficient_data"
    assert insufficient_summary["alert"] is False
    assert insufficient_summary["champion_day_records"] == 150
    assert insufficient_summary["min_daily_records"] == 500
    assert insufficient_summary["evidently"] is None

    # Case 1: Clean in-distribution sample meeting min_records + no-drift control check -> NO alert
    clean_summary = run_champion_drift_check(
        mlflow_client,
        s3,
        day="2026-10-05",
        pipeline=pipeline,
        feature_columns=feat_cols,
        min_records=150,
        run_control=True,
        output_dir=tmp_path / "out1",
    )
    assert clean_summary["status"] == "ok"
    assert clean_summary["filtered_out_other_versions"] == 5
    assert clean_summary["champion_day_records"] == 150
    assert clean_summary["drift_share_threshold"] == 0.3
    assert clean_summary["control_experiment"]["passed"] is True
    assert clean_summary["control_experiment"]["dataset_drift"] is False
    assert clean_summary["control_experiment"]["prediction_drift"] is False
    assert clean_summary["alert"] is False
    assert clean_summary["evidently"]["dataset_drift"] is False
    assert clean_summary["evidently"]["prediction_drift"] is False
    assert Path(clean_summary["artifacts"]["local_html"]).is_file()
    assert Path(clean_summary["artifacts"]["local_json"]).is_file()

    # Case 2: Strongly shifted sample -> DRIFT alert
    shifted = clean.copy()
    for col in FEATURE_COLUMNS[:20]:
        shifted[col] = shifted[col] + 5.0
    shifted["Amount"] = shifted["Amount"] + 500.0
    shifted_preds = pipeline.predict(shifted)
    shifted_scores = pipeline.decision_function(shifted)
    drifted_records = []
    for i, row in shifted.iterrows():
        prob = round(
            1.0 / (1.0 + float(np.exp(-max(-500.0, min(500.0, float(shifted_scores[i])))))), 6
        )
        drifted_records.append(
            record_of(
                {c: float(row[c]) for c in FEATURE_COLUMNS},
                prob,
                bool(shifted_preds[i] == 1),
                "5",
                order_id=f"d-{i}",
                prediction=int(shifted_preds[i]),
            )
        )
    s3.put_object(
        Bucket="inference-logs",
        Key="predictions/date=2026-10-06/pod-a-120000000000.jsonl",
        Body="".join(json.dumps(r) + "\n" for r in drifted_records).encode("utf-8"),
    )

    drifted_summary = run_champion_drift_check(
        mlflow_client,
        s3,
        day="2026-10-06",
        pipeline=pipeline,
        feature_columns=feat_cols,
        min_records=150,
        output_dir=tmp_path / "out2",
    )
    assert drifted_summary["status"] == "drift"
    assert drifted_summary["alert"] is True
    assert drifted_summary["evidently"]["dataset_drift"] is True
    assert drifted_summary["evidently"]["drifted_columns_share"] >= 0.3
    assert Path(drifted_summary["artifacts"]["local_html"]).is_file()
    assert Path(drifted_summary["artifacts"]["local_json"]).is_file()

    # Also verify direct drift_report helper returns parseable snapshot
    direct = drift_report(
        pd.DataFrame({"Amount": [1.0, 2.0, 3.0] * 20, "fraud_probability": [0.1, 0.2, 0.1] * 20}),
        pd.DataFrame(
            {"Amount": [50.0, 60.0, 70.0] * 20, "fraud_probability": [0.9, 0.95, 0.9] * 20}
        ),
        numeric=["Amount"],
        categorical=[],
    )
    direct_summary = summarize_evidently_snapshot(direct)
    assert direct_summary["dataset_drift"] is True
    assert direct_summary["prediction_drift"] is True
