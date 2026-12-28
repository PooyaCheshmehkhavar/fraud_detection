"""Tests for multi-channel alerting and the Airflow daily drift monitoring DAG."""

from __future__ import annotations

import ast
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from fraud_detection.alerting import format_drift_alert, send_alert

DAG_PATH = Path(__file__).resolve().parents[1] / "dags" / "drift_monitoring_dag.py"


def _load_dag_module() -> Any:
    spec = importlib.util.spec_from_file_location("drift_monitoring_dag", DAG_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _CaptureWebhook:
    """Ephemeral localhost HTTP webhook server for testing real HTTP alert delivery."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        received = self.received

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                received.append(json.loads(body.decode("utf-8")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/webhook"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


def test_alerting_module_delivers_webhook_and_audit_log(tmp_path: Path) -> None:
    audit_file = tmp_path / "alerts.jsonl"
    summary = {
        "day": "2026-10-06",
        "champion_version": "1",
        "champion_run_id": "run-123",
        "reference_key": "s3://orders-landing/snapshots/fraud_train.csv",
        "champion_day_records": 400,
        "alert": True,
        "evidently": {
            "dataset_drift_detected": True,
            "drifted_columns_count": 24,
            "drifted_columns_share": 0.8,
            "drifted_features": ["Amount", "Time", "V1", "V14"],
            "prediction_column": "fraud_probability",
            "prediction_drift_detected": True,
            "prediction_p_value": 0.0,
        },
        "concept_drift": {"status": "insufficient_labels", "matched_orders": 0},
        "artifacts": {
            "s3_html": "s3://inference-logs/drift-reports/date=2026-10-06/model_version=1/evidently-2026-10-06.html",
            "s3_json": "s3://inference-logs/drift-reports/date=2026-10-06/model_version=1/evidently-2026-10-06.json",
        },
    }

    severity, title, details = format_drift_alert(summary)
    assert severity == "CRITICAL"
    assert "v1" in title and "2026-10-06" in title
    assert details["drifted_features_count"] == 24

    with _CaptureWebhook() as hook:
        result = send_alert(
            event_type="DRIFT_DETECTED",
            severity=severity,
            title=title,
            message="Significant feature and prediction drift detected.",
            details=details,
            webhook_url=hook.url,
            audit_log_path=audit_file,
        )

    assert result["delivered"] is True
    assert result["errors"] == []
    assert result["channels"]["webhook"]["status"] == 200
    assert len(hook.received) == 1
    assert hook.received[0]["event_type"] == "DRIFT_DETECTED"
    assert hook.received[0]["severity"] == "CRITICAL"
    assert "Amount" in hook.received[0]["details"]["top_drifted_features"]

    lines = audit_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event_type"] == "DRIFT_DETECTED"


def test_airflow_dag_ast_has_schedule_tasks_and_failure_callbacks() -> None:
    source = DAG_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    expected_funcs = {
        "prepare_drift_run",
        "preflight_services",
        "evaluate_drift_result",
        "send_drift_alert",
        "record_healthy_day",
        "record_insufficient_data",
        "alert_pipeline_retry",
        "alert_pipeline_failure",
    }
    assert expected_funcs.issubset(func_names)
    assert 'dag_id="fraud_drift_monitoring"' in source
    assert 'CronTriggerTimetable("0 1 * * *"' in source
    assert '"drift_share": Param(0.3' in source
    assert '"min_records": Param(500' in source
    assert '"control_check": Param(True' in source
    assert "on_failure_callback=alert_pipeline_failure" in source
    assert '"on_retry_callback": alert_pipeline_retry' in source
    assert '"on_failure_callback": alert_pipeline_failure' in source
    assert "dagrun_timeout=" in source


def test_dag_branching_and_immediate_drift_and_failure_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dag_mod = _load_dag_module()
    audit_file = tmp_path / "airflow-alerts.jsonl"

    # 1. Clean day (both dataset_drift & prediction_drift False) -> record_healthy_day
    healthy_summary = {
        "day": "2026-10-05",
        "champion_version": "1",
        "alert": False,
        "evidently": {"dataset_drift": False, "prediction_drift": False},
    }
    assert dag_mod.decide_drift_branch(healthy_summary) == "record_healthy_day"

    # 1b. Only dataset_drift=True (>=30% features drifted) -> send_drift_alert
    assert (
        dag_mod.decide_drift_branch(
            {"evidently": {"dataset_drift": True, "prediction_drift": False}}
        )
        == "send_drift_alert"
    )
    # 1c. Only prediction_drift=True -> send_drift_alert
    assert (
        dag_mod.decide_drift_branch(
            {"evidently": {"dataset_drift": False, "prediction_drift": True}}
        )
        == "send_drift_alert"
    )
    # 1d. Insufficient daily records (< 500) -> record_insufficient_data (no false alarm)
    assert (
        dag_mod.decide_drift_branch(
            {"status": "insufficient_data", "champion_day_records": 320, "min_daily_records": 500}
        )
        == "record_insufficient_data"
    )

    # 2. Missing summary file -> raises FileNotFoundError (causes task failure -> failure alert)
    with pytest.raises(FileNotFoundError, match=r"summary-\*\.json"):
        dag_mod.resolve_summary_file(tmp_path)

    # 3. Drifted day -> routes to send_drift_alert and fires immediate DRIFT_DETECTED alert
    drifted_summary = {
        "day": "2026-10-06",
        "champion_version": "1",
        "champion_run_id": "run-xyz",
        "reference_key": "s3://orders-landing/snapshots/fraud_train.csv",
        "champion_day_records": 400,
        "alert": True,
        "evidently": {
            "dataset_drift_detected": True,
            "drifted_columns_count": 24,
            "drifted_columns_share": 0.8,
            "drifted_features": ["Amount", "V1", "V14"],
            "prediction_column": "fraud_probability",
            "prediction_drift_detected": True,
            "prediction_p_value": 0.0,
        },
        "concept_drift": {"status": "ok", "matched_orders": 30},
        "artifacts": {
            "s3_html": "s3://inference-logs/drift-reports/date=2026-10-06/model_version=1/evidently-2026-10-06.html",
            "s3_json": "s3://inference-logs/drift-reports/date=2026-10-06/model_version=1/evidently-2026-10-06.json",
        },
    }
    summary_path = tmp_path / "summary-2026-10-06-v1.json"
    summary_path.write_text(json.dumps(drifted_summary), encoding="utf-8")
    assert dag_mod.resolve_summary_file(tmp_path) == summary_path
    assert dag_mod.decide_drift_branch(drifted_summary) == "send_drift_alert"

    with _CaptureWebhook() as hook:
        monkeypatch.setenv("DRIFT_ALERT_WEBHOOK_URL", hook.url)
        monkeypatch.setattr(dag_mod, "DEFAULT_AUDIT_LOG", str(audit_file))

        # Fire drift alert
        sev, title, msg, details = dag_mod.format_drift_alert_from_summary(drifted_summary)
        drift_delivery = dag_mod.notify_alert(
            event_type="DRIFT_DETECTED",
            severity=sev,
            title=title,
            message=msg,
            details=details,
        )
        assert drift_delivery["errors"] == []

        # Fire immediate retry alert on first monitoring failure
        fake_ctx = {
            "dag": SimpleNamespace(dag_id="fraud_drift_monitoring"),
            "dag_run": SimpleNamespace(run_id="scheduled__2026-10-07T01:00:00+00:00"),
            "task_instance": SimpleNamespace(
                dag_id="fraud_drift_monitoring",
                task_id="run_evidently_drift",
                run_id="scheduled__2026-10-07T01:00:00+00:00",
                try_number=1,
                log_url="http://localhost:8081/dags/fraud_drift_monitoring/runs/1/tasks/run_evidently_drift",
            ),
            "logical_date": "2026-10-07T01:00:00+00:00",
            "exception": ValueError(
                "snapshots/fraud_train.csv is not the file version 1 was trained on"
            ),
        }
        retry_delivery = dag_mod.alert_pipeline_retry(fake_ctx)
        assert retry_delivery["errors"] == []

        # Fire immediate CRITICAL failure alert when monitoring pipeline fails
        fake_ctx["task_instance"].try_number = 2
        fail_delivery = dag_mod.alert_pipeline_failure(fake_ctx)
        assert fail_delivery["errors"] == []

    assert [evt["event_type"] for evt in hook.received] == [
        "DRIFT_DETECTED",
        "MONITORING_PIPELINE_RETRY",
        "MONITORING_PIPELINE_FAILURE",
    ]
    assert hook.received[0]["severity"] == "CRITICAL"
    assert hook.received[1]["severity"] == "WARNING"
    assert hook.received[2]["severity"] == "CRITICAL"
    assert "not the file version 1 was trained on" in hook.received[2]["details"]["exception"]
    assert hook.received[2]["details"]["task_id"] == "run_evidently_drift"

    audit_records = [
        json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(audit_records) == 3
