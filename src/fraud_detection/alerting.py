"""Multi-channel immediate alerting for Fraud Detection drift & pipeline failures.

Supported channels (configured via environment variables, all stdlib-only):
- ``DRIFT_ALERT_WEBHOOK_URL``: Generic HTTP JSON webhook (compatible with Slack,
  Mattermost, Discord, Google Chat, ntfy, Alertmanager, or custom receivers).
- ``ALERT_TELEGRAM_BOT_TOKEN`` + ``ALERT_TELEGRAM_CHAT_ID``: Telegram Bot API alert.
- ``DRIFT_ALERT_AUDIT_LOG``: Optional local JSONL file path where every fired alert
  is appended for immutable auditability and offline inspection.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def build_alert_payload(
    *,
    event_type: str,
    severity: str,
    title: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a structured alert envelope compatible with Slack/Discord/generic webhooks."""
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    detail_dict = details or {}
    text = f"[{severity.upper()}] {title}\n{message}"
    if detail_dict:
        compact = "\n".join(f"- {k}: {v}" for k, v in detail_dict.items())
        text = f"{text}\n{compact}"

    return {
        "timestamp": timestamp,
        "service": "fraud-detection",
        "event_type": event_type,
        "severity": severity.upper(),
        "title": title,
        "message": message,
        "details": detail_dict,
        # Slack / Mattermost use "text"; Discord uses "content"
        "text": text,
        "content": text,
    }


def _post_json(url: str, payload: dict[str, Any], *, timeout: float = 10.0) -> int:
    data = json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "fraud-detection-alerter/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def send_alert(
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
    """Dispatch an alert immediately across all configured channels and return delivery results."""
    payload = build_alert_payload(
        event_type=event_type,
        severity=severity,
        title=title,
        message=message,
        details=details,
    )
    log_level = logging.CRITICAL if severity.upper() == "CRITICAL" else logging.WARNING
    log.log(log_level, "ALERT [%s/%s] %s — %s | %s", event_type, severity, title, message, details)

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
        str(audit_log_path)
        if audit_log_path is not None
        else os.getenv("DRIFT_ALERT_AUDIT_LOG", "")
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
            err = f"audit_log failed: {exc}"
            delivery["channels"]["audit_log"] = {"ok": False, "error": str(exc)}
            delivery["errors"].append(err)
            log.exception("Failed writing alert to audit log %s", resolved_audit)

    if resolved_webhook:
        try:
            status_code = _post_json(resolved_webhook, payload, timeout=timeout)
            delivery["channels"]["webhook"] = {"ok": True, "status": status_code}
            delivery["delivered"] = True
        except Exception as exc:
            err = f"webhook failed: {exc}"
            delivery["channels"]["webhook"] = {"ok": False, "error": str(exc)}
            delivery["errors"].append(err)
            log.exception("Failed delivering alert to webhook %s", resolved_webhook)

    if resolved_tg_token and resolved_tg_chat:
        tg_url = f"https://api.telegram.org/bot{resolved_tg_token}/sendMessage"
        try:
            status_code = _post_json(
                tg_url,
                {"chat_id": resolved_tg_chat, "text": payload["text"]},
                timeout=timeout,
            )
            delivery["channels"]["telegram"] = {"ok": True, "status": status_code}
            delivery["delivered"] = True
        except Exception as exc:
            err = f"telegram failed: {exc}"
            delivery["channels"]["telegram"] = {"ok": False, "error": str(exc)}
            delivery["errors"].append(err)
            log.exception("Failed delivering alert to Telegram chat %s", resolved_tg_chat)

    return delivery


def format_drift_alert(summary: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Build (severity, title, details) from a ``run_champion_drift_check`` summary dict."""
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
        reasons.append(f"concept drift (recall={m.get('recall_fraud')}, f1={m.get('f1_fraud')})")

    severity = (
        "CRITICAL"
        if (cd.get("status") == "drift" or ev.get("prediction_drift_detected"))
        else "WARNING"
    )
    title = f"Drift detected for fraud-detection champion v{version} on {day}"
    drifted_feats = ev.get("drifted_features") or []
    artifacts = summary.get("artifacts") or {}
    details: dict[str, Any] = {
        "day": day,
        "champion_version": version,
        "champion_run_id": summary.get("champion_run_id"),
        "reference_snapshot": summary.get("reference_key"),
        "champion_records": summary.get("champion_day_records"),
        "triggers": ", ".join(reasons) or "drift alert flag set",
        "drifted_features_count": ev.get("drifted_columns_count", 0),
        "drifted_features_share": ev.get("drifted_columns_share", 0.0),
        "top_drifted_features": ", ".join(drifted_feats[:10]) if drifted_feats else "none",
        "prediction_p_value": ev.get("prediction_p_value"),
        "concept_drift_status": cd.get("status"),
        "s3_html_report": artifacts.get("s3_html"),
        "s3_json_report": artifacts.get("s3_json"),
    }
    return severity, title, details
