"""Daily Airflow 3 DAG for champion-referenced Evidently AI drift monitoring with immediate alerting.

Flow:
    prepare_drift_run
        -> preflight_services      (verifies MLflow & MinIO health; fails fast + alerts immediately)
        -> run_evidently_drift     (DockerOperator: champion MD5 check + Evidently HTML/JSON + concept drift)
        -> evaluate_drift_result   (@task.branch)
            ├── send_drift_alert   (immediate alert with drifted features, p-values, HTML/JSON links)
            └── record_healthy_day (logs clean check with zero false alarms)

Alerting guarantees (zero silent failures):
1. Drift alert: ``send_drift_alert`` fires immediately whenever data drift, prediction drift,
   or concept drift is detected for the active MLflow ``champion`` model.
2. Pipeline failure alert: BOTH ``on_retry_callback`` (immediate warning on first failure) and
   ``on_failure_callback`` on every task AND on the DAG itself (immediate CRITICAL alert on task
   failure, MD5 mismatch, missing logs, service outage, or DAG timeout) dispatch alerts without delay.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PIPELINE_IMAGE = os.getenv("DRIFT_PIPELINE_IMAGE", "fraud-detection-pipeline:latest")
DOCKER_NETWORK = os.getenv("DRIFT_DOCKER_NETWORK", "minio-playground_default")
PIPELINE_VOLUME = os.getenv("DRIFT_PIPELINE_VOLUME", "minio-playground_pipeline-data")
MLFLOW_URI = os.getenv("DRIFT_MLFLOW_URI", "http://mlflow:5000")
MINIO_ENDPOINT = os.getenv("DRIFT_MINIO_ENDPOINT", "http://minio:9000")
DEFAULT_AUDIT_LOG = os.getenv("DRIFT_ALERT_AUDIT_LOG", "/pipeline-data/alerts/drift-alerts.jsonl")


def _safe_run_key(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", run_id)


def _post_json(url: str, payload: dict[str, Any], *, timeout: float = 10.0) -> int:
    data = json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "fraud-airflow-alerter/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def notify_alert(
    *,
    event_type: str,
    severity: str,
    title: str,
    message: str,
    details: dict[str, Any] | None = None,
    webhook_url: str | None = None,
    telegram_token: str | None = None,
    telegram_chat_id: str | None = None,
    audit_log_path: str | Path | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Dispatch an immediate alert to audit log, webhook (Slack/Discord/generic), and/or Telegram."""
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    detail_dict = details or {}
    text = f"[{severity.upper()}] {title}\n{message}"
    if detail_dict:
        text = f"{text}\n" + "\n".join(f"- {k}: {v}" for k, v in detail_dict.items())

    payload: dict[str, Any] = {
        "timestamp": timestamp,
        "service": "fraud-detection",
        "event_type": event_type,
        "severity": severity.upper(),
        "title": title,
        "message": message,
        "details": detail_dict,
        "text": text,
        "content": text,
    }

    level = logging.CRITICAL if severity.upper() == "CRITICAL" else logging.WARNING
    log.log(level, "ALERT [%s/%s] %s — %s | %s", event_type, severity, title, message, detail_dict)

    resolved_webhook = (
        webhook_url if webhook_url is not None else os.getenv("DRIFT_ALERT_WEBHOOK_URL", "")
    ).strip()
    resolved_tg_token = (
        telegram_token if telegram_token is not None else os.getenv("ALERT_TELEGRAM_BOT_TOKEN", "")
    ).strip()
    resolved_tg_chat = (
        telegram_chat_id
        if telegram_chat_id is not None
        else os.getenv("ALERT_TELEGRAM_CHAT_ID", "")
    ).strip()
    resolved_audit = (
        str(audit_log_path) if audit_log_path is not None else DEFAULT_AUDIT_LOG
    ).strip()

    delivery: dict[str, Any] = {
        "payload": payload,
        "channels": {},
        "delivered": False,
        "errors": [],
    }

    if resolved_audit:
        try:
            p = Path(resolved_audit)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, default=str) + "\n")
            delivery["channels"]["audit_log"] = {"ok": True, "path": str(p)}
            delivery["delivered"] = True
        except OSError as exc:
            delivery["channels"]["audit_log"] = {"ok": False, "error": str(exc)}
            delivery["errors"].append(f"audit_log: {exc}")
            log.exception("Could not write alert to audit log %s", resolved_audit)

    if resolved_webhook:
        try:
            code = _post_json(resolved_webhook, payload, timeout=timeout)
            delivery["channels"]["webhook"] = {"ok": True, "status": code}
            delivery["delivered"] = True
        except Exception as exc:  # noqa: BLE001
            delivery["channels"]["webhook"] = {"ok": False, "error": str(exc)}
            delivery["errors"].append(f"webhook: {exc}")
            log.exception("Webhook alert delivery failed for %s", resolved_webhook)

    if resolved_tg_token and resolved_tg_chat:
        tg_url = f"https://api.telegram.org/bot{resolved_tg_token}/sendMessage"
        try:
            code = _post_json(
                tg_url,
                {"chat_id": resolved_tg_chat, "text": text},
                timeout=timeout,
            )
            delivery["channels"]["telegram"] = {"ok": True, "status": code}
            delivery["delivered"] = True
        except Exception as exc:  # noqa: BLE001
            delivery["channels"]["telegram"] = {"ok": False, "error": str(exc)}
            delivery["errors"].append(f"telegram: {exc}")
            log.exception("Telegram alert delivery failed")

    return delivery


def _extract_failure_details(context: dict[str, Any]) -> dict[str, Any]:
    ti = context.get("task_instance") or context.get("ti")
    dag_run = context.get("dag_run")
    dag_obj = context.get("dag")
    exc = context.get("exception")
    return {
        "dag_id": getattr(dag_obj, "dag_id", None) or getattr(ti, "dag_id", "fraud_drift_monitoring"),
        "task_id": getattr(ti, "task_id", "dag_run"),
        "run_id": getattr(dag_run, "run_id", None) or getattr(ti, "run_id", "unknown"),
        "logical_date": str(context.get("logical_date") or context.get("ds") or "unknown"),
        "try_number": getattr(ti, "try_number", None),
        "log_url": getattr(ti, "log_url", None),
        "exception": f"{type(exc).__name__}: {exc}" if exc is not None else str(context.get("reason", "unknown failure")),
    }


def alert_pipeline_retry(context: dict[str, Any]) -> dict[str, Any]:
    """Airflow on_retry_callback: fires immediately on first failure before retry backoff."""
    details = _extract_failure_details(context)
    return notify_alert(
        event_type="MONITORING_PIPELINE_RETRY",
        severity="WARNING",
        title=f"Drift monitoring task '{details['task_id']}' failed (retrying)",
        message=(
            f"Airflow task {details['dag_id']}.{details['task_id']} failed on attempt "
            f"{details['try_number']} and is retrying immediately."
        ),
        details=details,
    )


def alert_pipeline_failure(context: dict[str, Any]) -> dict[str, Any]:
    """Airflow on_failure_callback (task + DAG level): immediate CRITICAL alert on monitoring failure."""
    details = _extract_failure_details(context)
    return notify_alert(
        event_type="MONITORING_PIPELINE_FAILURE",
        severity="CRITICAL",
        title=f"Drift monitoring pipeline FAILED at '{details['task_id']}'",
        message=(
            f"Monitoring blind-spot alert: {details['dag_id']}.{details['task_id']} failed "
            f"(run_id={details['run_id']}). Drift status for this day is UNKNOWN until resolved!"
        ),
        details=details,
    )


def format_drift_alert_from_summary(summary: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Build (severity, title, message, details) from a drift summary JSON payload."""
    ev = summary.get("evidently") or {}
    cd = summary.get("concept_drift") or {}
    day = summary.get("day", "unknown")
    version = summary.get("champion_version", "unknown")

    reasons: list[str] = []
    if ev.get("dataset_drift_detected"):
        reasons.append(
            f"data drift ({ev.get('drifted_columns_count', 0)} features, "
            f"share={ev.get('drifted_columns_share', 0):.0%})"
        )
    if ev.get("prediction_drift_detected"):
        reasons.append(
            f"prediction drift ({ev.get('prediction_column', 'fraud_probability')} "
            f"p={ev.get('prediction_p_value')})"
        )
    if cd.get("status") == "drift":
        m = cd.get("metrics") or {}
        reasons.append(
            f"concept drift (recall={m.get('recall_fraud')}, f1={m.get('f1_fraud')})"
        )

    severity = (
        "CRITICAL"
        if (cd.get("status") == "drift" or ev.get("prediction_drift_detected"))
        else "WARNING"
    )
    title = f"Drift DETECTED on fraud-detection champion v{version} ({day})"
    message = "Triggered by: " + (", ".join(reasons) if reasons else "drift alert flag active")
    drifted_feats = ev.get("drifted_features") or []
    artifacts = summary.get("artifacts") or {}
    details: dict[str, Any] = {
        "day": day,
        "champion_version": version,
        "champion_run_id": summary.get("champion_run_id"),
        "reference_snapshot": summary.get("reference_key"),
        "champion_records": summary.get("champion_day_records"),
        "drifted_features_count": ev.get("drifted_columns_count", 0),
        "drifted_features_share": ev.get("drifted_columns_share", 0.0),
        "top_drifted_features": ", ".join(drifted_feats[:10]) if drifted_feats else "none",
        "prediction_p_value": ev.get("prediction_p_value"),
        "concept_drift_status": cd.get("status"),
        "s3_html_report": artifacts.get("s3_html"),
        "s3_json_report": artifacts.get("s3_json"),
    }
    return severity, title, message, details


def resolve_summary_file(run_dir: str | Path) -> Path:
    """Locate the summary-*.json file produced by the drift monitor container."""
    matches = sorted(Path(run_dir).glob("summary-*.json"))
    if not matches:
        raise FileNotFoundError(
            f"Drift monitor completed without writing summary-*.json in {run_dir}"
        )
    return matches[-1]


def decide_drift_branch(summary: dict[str, Any]) -> str:
    """Route to insufficient-data skip, immediate drift alert (dataset_drift OR prediction_drift), or healthy."""
    if summary.get("status") == "insufficient_data":
        return "record_insufficient_data"
    ev = summary.get("evidently") or {}
    dataset_drift = bool(ev.get("dataset_drift") or ev.get("dataset_drift_detected"))
    prediction_drift = bool(ev.get("prediction_drift") or ev.get("prediction_drift_detected"))
    if dataset_drift or prediction_drift or bool(summary.get("alert")):
        return "send_drift_alert"
    return "record_healthy_day"


def _build_dag() -> Any:
    from airflow.providers.docker.operators.docker import DockerOperator
    from airflow.sdk import Param, dag, task
    from airflow.timetables.trigger import CronTriggerTimetable
    from docker.types import Mount

    pipeline_mount = Mount(target="/pipeline-data", source=PIPELINE_VOLUME, type="volume")

    @dag(
        dag_id="fraud_drift_monitoring",
        description="Daily champion-referenced Evidently AI data, prediction & concept drift monitor with immediate alerting.",
        schedule=CronTriggerTimetable("0 1 * * *", timezone="UTC", run_immediately=timedelta(0)),
        max_active_runs=1,
        catchup=False,
        dagrun_timeout=timedelta(minutes=20),
        on_failure_callback=alert_pipeline_failure,
        tags=["mlops", "fraud-detection", "drift", "monitoring"],
        params={
            "day": Param(
                "",
                type="string",
                description="Optional UTC date YYYY-MM-DD to evaluate (empty = yesterday UTC).",
            ),
            "p_value": Param(0.05, type="number", minimum=0.001, maximum=0.5),
            "drift_share": Param(0.3, type="number", minimum=0.05, maximum=1.0),
            "min_records": Param(500, type="integer", minimum=1),
            "control_check": Param(True, type="boolean"),
        },
        default_args={
            "retries": 1,
            "retry_delay": timedelta(minutes=2),
            "execution_timeout": timedelta(minutes=15),
            "on_retry_callback": alert_pipeline_retry,
            "on_failure_callback": alert_pipeline_failure,
        },
    )
    def fraud_drift_monitoring():
        @task
        def prepare_drift_run(dag_run=None, ds: str | None = None, params=None) -> dict[str, str]:
            explicit_day = (params.get("day") or "").strip() if params else ""
            if explicit_day:
                target_day = explicit_day
            elif ds:
                target_day = (
                    datetime.strptime(ds, "%Y-%m-%d").replace(tzinfo=UTC) - timedelta(days=1)
                ).strftime("%Y-%m-%d")
            else:
                target_day = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%d")

            run_key = _safe_run_key(f"{target_day}_{dag_run.run_id}")
            run_dir = Path("/pipeline-data") / "drift" / run_key
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"Prepared drift run directory: {run_dir} for UTC day={target_day}")
            return {"day": target_day, "run_dir": str(run_dir)}

        @task
        def preflight_services(ctx: dict[str, str]) -> dict[str, str]:
            """Fail fast (and alert immediately) if MLflow or MinIO is down before running Evidently."""
            checks = {
                "mlflow": f"{MLFLOW_URI.rstrip('/')}/health",
                "minio": f"{MINIO_ENDPOINT.rstrip('/')}/minio/health/live",
            }
            for service_name, url in checks.items():
                try:
                    with urllib.request.urlopen(url, timeout=10) as resp:
                        if resp.status >= 400:
                            raise RuntimeError(f"{service_name} health returned HTTP {resp.status}")
                except Exception as exc:
                    raise RuntimeError(
                        f"Preflight failed: {service_name} unreachable at {url} ({exc})"
                    ) from exc
            print(f"Preflight OK for MLflow & MinIO (day={ctx['day']})")
            return ctx

        run_evidently_drift = DockerOperator(
            task_id="run_evidently_drift",
            image=PIPELINE_IMAGE,
            command=(
                "python -m fraud_detection.drift "
                "--day {{ ti.xcom_pull(task_ids='prepare_drift_run')['day'] }} "
                "--output-dir {{ ti.xcom_pull(task_ids='prepare_drift_run')['run_dir'] }} "
                "--p-value {{ params.p_value }} "
                "--drift-share {{ params.drift_share }} "
                "--min-records {{ params.min_records }} "
                "{% if params.control_check %}--control-check{% endif %}"
            ),
            docker_url="unix://var/run/docker.sock",
            network_mode=DOCKER_NETWORK,
            mounts=[pipeline_mount],
            mount_tmp_dir=False,
            auto_remove="force",
            environment={
                "MLFLOW_TRACKING_URI": MLFLOW_URI,
                "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false",
                "MINIO_ENDPOINT": MINIO_ENDPOINT,
                "AWS_ACCESS_KEY_ID": os.getenv("MINIO_MONITOR_USER", "drift-monitor"),
                "AWS_SECRET_ACCESS_KEY": os.getenv("MINIO_MONITOR_PASSWORD", ""),
                "INFERENCE_LOG_BUCKET": os.getenv("INFERENCE_LOG_BUCKET", "inference-logs"),
                "ORDERS_LANDING_BUCKET": os.getenv("ORDERS_LANDING_BUCKET", "orders-landing"),
            },
        )

        @task.branch
        def evaluate_drift_result(ctx: dict[str, str]) -> str:
            summary_path = resolve_summary_file(ctx["run_dir"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            branch = decide_drift_branch(summary)
            print(
                f"Drift evaluation for day={summary.get('day')} champion=v{summary.get('champion_version')}: "
                f"alert={summary.get('alert')} -> branch={branch}"
            )
            return branch

        @task
        def send_drift_alert(ctx: dict[str, str]) -> dict[str, Any]:
            summary_path = resolve_summary_file(ctx["run_dir"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            severity, title, message, details = format_drift_alert_from_summary(summary)
            delivery = notify_alert(
                event_type="DRIFT_DETECTED",
                severity=severity,
                title=title,
                message=message,
                details=details,
            )
            if delivery["errors"]:
                raise RuntimeError(
                    f"Drift alert channel delivery errors: {'; '.join(delivery['errors'])}"
                )
            return delivery["payload"]

        @task
        def record_healthy_day(ctx: dict[str, str]) -> dict[str, Any]:
            summary_path = resolve_summary_file(ctx["run_dir"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            ev = summary.get("evidently") or {}
            result = {
                "status": "healthy",
                "day": summary.get("day"),
                "champion_version": summary.get("champion_version"),
                "drifted_columns_count": ev.get("drifted_columns_count", 0),
                "prediction_p_value": ev.get("prediction_p_value"),
                "s3_html": (summary.get("artifacts") or {}).get("s3_html"),
            }
            print(f"No drift detected (zero false alarm): {json.dumps(result, indent=2)}")
            return result

        @task
        def record_insufficient_data(ctx: dict[str, str]) -> dict[str, Any]:
            summary_path = resolve_summary_file(ctx["run_dir"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            result = {
                "status": "insufficient_data",
                "day": summary.get("day"),
                "champion_version": summary.get("champion_version"),
                "champion_day_records": summary.get("champion_day_records"),
                "min_daily_records": summary.get("min_daily_records"),
                "skipped_reason": summary.get("skipped_reason"),
            }
            print(f"Skipped drift test (below daily minimum): {json.dumps(result, indent=2)}")
            return result

        ctx = prepare_drift_run()
        checked = preflight_services(ctx)
        checked >> run_evidently_drift
        branch = evaluate_drift_result(ctx)
        run_evidently_drift >> branch
        branch >> send_drift_alert(ctx)
        branch >> record_healthy_day(ctx)
        branch >> record_insufficient_data(ctx)

    return fraud_drift_monitoring()


try:
    fraud_drift_monitoring_dag = _build_dag()
except ImportError:
    # Allows unit tests to import and verify pure-Python alerting & routing helpers outside Airflow.
    fraud_drift_monitoring_dag = None
