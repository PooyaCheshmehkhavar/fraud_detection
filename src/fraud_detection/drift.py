"""Champion-referenced Evidently AI Data Drift & Concept Drift monitor for Fraud Detection.

Key guarantees:
- Resolves the active ``champion`` model version from MLflow, reads its training dataset path
  and integrity hash (``data_md5`` / ``data_sha256``) from the training run's MLflow tags,
  loads that exact snapshot from ``orders-landing/snapshots/``, and verifies the hash before
  running any drift comparison.
- Scores the reference dataset once with the ``champion`` model so the prediction distribution
  (``fraud_probability``) is compared alongside all input features via Evidently AI
  (``DataDriftPreset`` + ``ValueDrift``), producing both HTML and JSON reports.
- Filters daily JSONL inference logs strictly to records whose ``model_version`` equals the
  current champion version (preventing mixed-version noise during rolling updates).
- Joins live predictions with delayed ground-truth outcomes in ``orders-landing/outcomes/``
  on ``order_id`` to detect concept drift (precision, recall, F1, accuracy).
- Writes reports ONLY under ``drift-reports/`` in ``inference-logs``, respecting the
  least-privilege ``drift-monitor`` MinIO IAM policy.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import tempfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraud_detection.metrics import effective_probability
from fraud_detection.schema import FEATURE_COLUMNS

log = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "fraud-detection")
LANDING_BUCKET = os.getenv("ORDERS_LANDING_BUCKET", "orders-landing")
LOGS_BUCKET = os.getenv("INFERENCE_LOG_BUCKET", "inference-logs")
PREDICTION = "fraud_probability"
NUMERIC_FEATURES: list[str] = list(FEATURE_COLUMNS)
CATEGORICAL_FEATURES: list[str] = []

P_VALUE = 0.05
DRIFT_SHARE = 0.3
MIN_DAILY_RECORDS = 500
PSI_WARN_THRESHOLD = 0.10
PSI_DRIFT_THRESHOLD = 0.20
EPS = 1e-6


def _patch_pandas_for_evidently() -> None:
    """Restore ``infer_dtype_from_object`` alias removed in pandas 3.x for evidently==0.7.23."""
    import pandas.core.dtypes.common as pd_common

    if not hasattr(pd_common, "infer_dtype_from_object"):
        pd_common.infer_dtype_from_object = pd_common.pandas_dtype  # type: ignore[attr-defined]


def read(s3: Any, bucket: str, key: str) -> bytes:
    """Read raw bytes of an object from S3/MinIO."""
    return bytes(s3.get_object(Bucket=bucket, Key=key)["Body"].read())


def champion_reference(
    client: Any,
    s3: Any,
    *,
    model_name: str = MODEL_NAME,
    landing_bucket: str = LANDING_BUCKET,
) -> tuple[Any, str, pd.DataFrame]:
    """Return the champion model version and the exact snapshot it was trained on, verified by hash."""
    version = client.get_model_version_by_alias(model_name, "champion")
    tags = client.get_run(version.run_id).data.tags
    if "data_path" not in tags:
        raise ValueError(
            f"MLflow run {version.run_id} for {model_name} v{version.version} is missing 'data_path' tag."
        )

    key = f"snapshots/{PurePath(tags['data_path']).name}"
    body = read(s3, landing_bucket, key)

    if "data_md5" in tags:
        actual_md5 = hashlib.md5(body, usedforsecurity=False).hexdigest()
        if actual_md5 != tags["data_md5"]:
            raise ValueError(
                f"{key} is not the file version {version.version} was trained on "
                f"(expected md5={tags['data_md5']}, got {actual_md5})"
            )
    elif "data_sha256" in tags:
        actual_sha = hashlib.sha256(body).hexdigest()
        if actual_sha != tags["data_sha256"]:
            raise ValueError(
                f"{key} is not the file version {version.version} was trained on "
                f"(expected sha256={tags['data_sha256']}, got {actual_sha})"
            )
    else:
        raise ValueError(
            f"MLflow run {version.run_id} for {model_name} v{version.version} is missing "
            "'data_md5' or 'data_sha256' tag."
        )

    return version, key, pd.read_csv(io.BytesIO(body))


def load_champion_pipeline(
    version: Any,
    tracking_uri: str | None = None,
) -> tuple[Any, list[str]]:
    """Download and unpickle the champion model artifact from MLflow."""
    resolved_uri = (tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or "").strip()

    with tempfile.TemporaryDirectory(prefix="champion_model_") as tmp_dir:
        dest = Path(tmp_dir) / "model.joblib"
        source = getattr(version, "source", "") or ""
        downloaded = False

        if resolved_uri.startswith(("http://", "https://")) and source.startswith(
            "mlflow-artifacts:/"
        ):
            rel_path = source[len("mlflow-artifacts:/") :].lstrip("/")
            if not rel_path.endswith(".joblib"):
                rel_path = f"{rel_path.rstrip('/')}/model.joblib"
            proxy_url = f"{resolved_uri.rstrip('/')}/api/2.0/mlflow-artifacts/artifacts/{rel_path}"
            try:
                with urllib.request.urlopen(proxy_url, timeout=30) as resp:
                    dest.write_bytes(resp.read())
                downloaded = True
            except Exception as exc:  # noqa: BLE001
                log.warning("HTTP artifact proxy download failed (%s); trying mlflow client.", exc)

        if not downloaded:
            import mlflow

            if resolved_uri:
                mlflow.set_tracking_uri(resolved_uri)
            local_path = Path(
                mlflow.artifacts.download_artifacts(artifact_uri=source, dst_path=tmp_dir)
            )
            if local_path.is_dir():
                candidates = list(local_path.rglob("*.joblib"))
                if not candidates:
                    raise FileNotFoundError(
                        f"No .joblib artifact found under downloaded MLflow path {local_path}"
                    )
                dest = candidates[0]
            else:
                dest = local_path

        artifact = joblib.load(dest)
        pipeline = artifact["pipeline"]
        feature_columns = list(artifact.get("feature_columns") or FEATURE_COLUMNS)
        return pipeline, feature_columns


def score_reference(
    pipeline: Any,
    reference: pd.DataFrame,
    feature_columns: list[str] | None = None,
    *,
    prediction_col: str = PREDICTION,
) -> pd.DataFrame:
    """Score the reference DataFrame once with the champion model to create the prediction column."""
    cols = list(feature_columns or FEATURE_COLUMNS)
    df = reference.copy()
    x_ref = df[cols]

    preds = pipeline.predict(x_ref)
    probs: np.ndarray | None = None
    scores: np.ndarray | None = None

    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(x_ref)[:, 1]
        except (AttributeError, NotImplementedError, ValueError):
            probs = None
    if hasattr(pipeline, "decision_function"):
        try:
            scores = pipeline.decision_function(x_ref)
        except (AttributeError, NotImplementedError, ValueError):
            scores = None

    eff_probs: list[float] = []
    for idx in range(len(df)):
        p_val = float(probs[idx]) if probs is not None else None
        s_val = float(scores[idx]) if scores is not None else None
        eff = effective_probability(p_val, s_val)
        eff_probs.append(round(float(eff if eff is not None else preds[idx]), 6))

    df[prediction_col] = eff_probs
    df["prediction"] = [int(p) for p in preds]
    df["is_fraud"] = [bool(int(p) == 1) for p in preds]
    if scores is not None:
        df["decision_score"] = [round(float(s), 6) for s in scores]
    return df


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    *,
    prediction_col: str = PREDICTION,
    p_value: float = P_VALUE,
    drift_share: float = DRIFT_SHARE,
) -> Any:
    """Run the Evidently report: input features via DataDriftPreset, predictions via ValueDrift."""
    _patch_pandas_for_evidently()
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset

    columns = numeric + categorical + [prediction_col]
    definition = DataDefinition(
        numerical_columns=numeric + [prediction_col],
        categorical_columns=categorical,
    )
    report = Report(
        [
            DataDriftPreset(
                columns=numeric + categorical,
                num_method="ks",
                cat_method="chisquare",
                threshold=p_value,
                drift_share=drift_share,
            ),
            ValueDrift(column=prediction_col, method="ks", threshold=p_value),
        ],
        include_tests=True,
    )
    return report.run(
        Dataset.from_pandas(current[columns], data_definition=definition),
        Dataset.from_pandas(reference[columns], data_definition=definition),
    )


def summarize_evidently_snapshot(
    snapshot: Any,
    *,
    prediction_col: str = PREDICTION,
) -> dict[str, Any]:
    """Extract key statistical drift findings and test pass/fail statuses from an Evidently snapshot."""
    raw = json.loads(snapshot.json())
    drifted_count = 0
    drifted_share = 0.0
    dataset_drift_detected = False
    prediction_drift_detected = False
    prediction_p_value: float | None = None
    drifted_features: list[str] = []
    feature_p_values: dict[str, float] = {}

    for metric in raw.get("metrics", []):
        name = str(metric.get("metric_name", ""))
        cfg = metric.get("config", {}) or {}
        val = metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(val, dict):
            drifted_count = round(float(val.get("count", 0)))
            drifted_share = round(float(val.get("share", 0.0)), 6)
        elif name.startswith("ValueDrift"):
            col = cfg.get("column")
            if col is None and "column=" in name:
                col = name.split("column=", 1)[1].split(",", 1)[0].split(")", 1)[0]
            if col is not None and isinstance(val, (int, float)):
                p_val = round(float(val), 6)
                if col == prediction_col:
                    prediction_p_value = p_val
                else:
                    feature_p_values[str(col)] = p_val

    failed_tests: list[str] = []
    for test in raw.get("tests", []):
        status_str = str(test.get("status", "")).upper()
        is_failed = status_str != "SUCCESS"
        test_name = str(test.get("name", ""))
        params = (test.get("metric_config", {}) or {}).get("params", {}) or {}
        metric_type = str(params.get("type", ""))
        col = params.get("column")

        if is_failed:
            failed_tests.append(test_name)

        if "DriftedColumnsCount" in metric_type or test_name.startswith("Share of Drifted Columns"):
            dataset_drift_detected = is_failed
        elif col == prediction_col:
            prediction_drift_detected = is_failed
        elif col is not None and is_failed:
            drifted_features.append(str(col))

    drifted_features = sorted(set(drifted_features))
    return {
        "dataset_drift": dataset_drift_detected,
        "prediction_drift": prediction_drift_detected,
        "dataset_drift_detected": dataset_drift_detected,
        "drifted_columns_count": drifted_count,
        "drifted_columns_share": drifted_share,
        "drifted_features": drifted_features,
        "prediction_column": prediction_col,
        "prediction_drift_detected": prediction_drift_detected,
        "prediction_p_value": prediction_p_value,
        "failed_tests_count": len(failed_tests),
        "failed_tests": failed_tests,
        "feature_p_values": feature_p_values,
    }


def compute_psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference quantile bin edges."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(live, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 1:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    n_bins = len(ref_counts)
    ref_pct = (ref_counts + 0.5) / (len(ref) + 0.5 * n_bins)
    cur_pct = (cur_counts + 0.5) / (len(cur) + 0.5 * n_bins)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_ks_statistic(reference: np.ndarray, live: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (pure NumPy, no SciPy required)."""
    ref = np.sort(np.asarray(reference, dtype=float))
    cur = np.sort(np.asarray(live, dtype=float))
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    combined = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, combined, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, combined, side="right") / len(cur)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def evaluate_data_drift(
    reference_df: pd.DataFrame,
    live_df: pd.DataFrame,
    features: list[str] | None = None,
) -> dict[str, Any]:
    """Compute feature-level PSI, KS, and standardized mean shift for one model version."""
    cols = [c for c in (features or list(FEATURE_COLUMNS)) if c in reference_df and c in live_df]
    per_feature: dict[str, dict[str, Any]] = {}
    drifted: list[str] = []
    warnings: list[str] = []

    for col in cols:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy()
        live_vals = pd.to_numeric(live_df[col], errors="coerce").dropna().to_numpy()
        if len(ref_vals) < 2 or len(live_vals) < 1:
            continue

        psi = compute_psi(ref_vals, live_vals)
        ks = compute_ks_statistic(ref_vals, live_vals)
        ref_mean = float(np.mean(ref_vals))
        ref_std = float(np.std(ref_vals))
        live_mean = float(np.mean(live_vals))
        z_shift = (live_mean - ref_mean) / ref_std if ref_std > EPS else 0.0

        if psi >= PSI_DRIFT_THRESHOLD:
            status = "drift"
            drifted.append(col)
        elif psi >= PSI_WARN_THRESHOLD:
            status = "warning"
            warnings.append(col)
        else:
            status = "ok"

        per_feature[col] = {
            "psi": round(psi, 6),
            "ks_statistic": round(ks, 6),
            "ref_mean": round(ref_mean, 6),
            "live_mean": round(live_mean, 6),
            "mean_z_shift": round(float(z_shift), 4),
            "status": status,
        }

    max_psi = max((m["psi"] for m in per_feature.values()), default=0.0)
    overall = "drift" if drifted else ("warning" if warnings else "ok")
    return {
        "overall_status": overall,
        "max_psi": round(max_psi, 6),
        "drifted_features": drifted,
        "warning_features": warnings,
        "feature_count": len(per_feature),
        "features": per_feature,
    }


def evaluate_concept_drift(
    live_df: pd.DataFrame,
    outcomes_df: pd.DataFrame | None,
    *,
    min_recall_fraud: float = 0.70,
    min_f1_fraud: float = 0.70,
    min_matched_orders: int = 5,
) -> dict[str, Any]:
    """Join live predictions with delayed ground-truth outcomes on order_id."""
    if (
        outcomes_df is None
        or outcomes_df.empty
        or live_df.empty
        or "order_id" not in live_df.columns
        or "order_id" not in outcomes_df.columns
    ):
        return {
            "status": "insufficient_labels",
            "matched_orders": 0,
            "metrics": None,
        }

    label_col = next(
        (c for c in ("actual_is_fraud", "is_fraud", "Class", "label") if c in outcomes_df.columns),
        None,
    )
    if label_col is None:
        return {
            "status": "insufficient_labels",
            "matched_orders": 0,
            "metrics": None,
        }

    preds = live_df[["order_id", "prediction", "is_fraud"]].dropna(subset=["order_id"]).copy()
    preds["order_id"] = preds["order_id"].astype(str)
    preds = preds.drop_duplicates(subset=["order_id"], keep="last")

    truth = outcomes_df[["order_id", label_col]].dropna(subset=["order_id", label_col]).copy()
    truth["order_id"] = truth["order_id"].astype(str)
    truth["actual"] = truth[label_col].astype(int)
    truth = truth.drop_duplicates(subset=["order_id"], keep="last")

    joined = preds.merge(truth[["order_id", "actual"]], on="order_id", how="inner")
    matched = len(joined)
    if matched == 0:
        return {
            "status": "insufficient_labels",
            "matched_orders": 0,
            "metrics": None,
        }

    y_pred = joined["prediction"].astype(int).to_numpy()
    y_true = joined["actual"].astype(int).to_numpy()

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / matched

    has_positives = (tp + fn) > 0
    if matched < min_matched_orders:
        status = "insufficient_labels"
    elif has_positives and (recall < min_recall_fraud or f1 < min_f1_fraud):
        status = "drift"
    else:
        status = "ok"

    return {
        "status": status,
        "matched_orders": matched,
        "thresholds": {
            "min_recall_fraud": min_recall_fraud,
            "min_f1_fraud": min_f1_fraud,
        },
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "precision_fraud": round(precision, 6),
            "recall_fraud": round(recall, 6),
            "f1_fraud": round(f1, 6),
            "accuracy": round(accuracy, 6),
            "predicted_fraud_rate": round(float(np.mean(y_pred)), 6),
            "actual_fraud_rate": round(float(np.mean(y_true)), 6),
        },
    }


def _list_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents") or []:
            key = item["Key"]
            if not key.endswith("/"):
                keys.append(key)
    return sorted(keys)


def load_inference_logs(
    client: Any,
    bucket: str,
    *,
    date: str | None = None,
) -> pd.DataFrame:
    """Read JSONL prediction records from inference-logs/predictions/... into a DataFrame."""
    prefix = f"predictions/date={date}/" if date else "predictions/"
    rows: list[dict[str, Any]] = []
    for key in _list_keys(client, bucket, prefix):
        if not key.endswith(".jsonl"):
            continue
        raw = client.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        for line in raw.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def load_reference_for_version(
    client: Any,
    landing_bucket: str,
    model_version: str,
    *,
    fallback_path: Path | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load the training reference dataset matching a specific model_version (non-MLflow fallback)."""
    candidates = [
        f"snapshots/model_version={model_version}/train.csv",
        f"training/model_version={model_version}/train.csv",
        "snapshots/latest/train.csv",
    ]
    for key in candidates:
        try:
            body = read(client, landing_bucket, key)
            return pd.read_csv(io.BytesIO(body)), f"s3://{landing_bucket}/{key}"
        except Exception as exc:  # noqa: BLE001
            log.debug("Reference candidate s3://%s/%s unavailable: %s", landing_bucket, key, exc)

    if fallback_path is not None and fallback_path.is_file():
        return pd.read_csv(fallback_path), str(fallback_path)

    raise FileNotFoundError(
        f"No training reference dataset found for model_version={model_version!r} "
        f"in s3://{landing_bucket}/ or fallback_path={fallback_path}"
    )


def load_outcomes(
    client: Any,
    landing_bucket: str,
    *,
    prefix: str = "outcomes/",
) -> pd.DataFrame:
    """Load delayed ground-truth outcomes keyed by order_id from orders-landing."""
    frames: list[pd.DataFrame] = []
    try:
        keys = _list_keys(client, landing_bucket, prefix)
    except Exception as exc:  # noqa: BLE001
        log.debug("No outcomes found under s3://%s/%s: %s", landing_bucket, prefix, exc)
        return pd.DataFrame()

    for key in keys:
        body = read(client, landing_bucket, key)
        if key.endswith(".csv"):
            frames.append(pd.read_csv(io.BytesIO(body)))
        elif key.endswith(".jsonl"):
            rows = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
            if rows:
                frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_control_experiment(
    reference_scored: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    *,
    sample_size: int = MIN_DAILY_RECORDS,
    prediction_col: str = PREDICTION,
    p_value: float = P_VALUE,
    drift_share: float = DRIFT_SHARE,
    random_state: int = 42,
) -> dict[str, Any]:
    """Negative-control experiment on clean no-drift data drawn from the reference distribution.

    Splits the reference dataset into a disjoint control sample and reference baseline and
    verifies that neither ``dataset_drift`` (>=30% drifted features) nor ``prediction_drift``
    triggers a false positive.
    """
    n_total = len(reference_scored)
    if n_total < 2:
        raise ValueError("Reference dataset has too few rows to run a control experiment.")

    effective_n = min(sample_size, max(1, n_total // 2))
    shuffled = reference_scored.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    control_current = shuffled.iloc[:effective_n].reset_index(drop=True)
    control_reference = shuffled.iloc[effective_n:].reset_index(drop=True)

    snapshot = drift_report(
        control_reference,
        control_current,
        numeric=numeric,
        categorical=categorical,
        prediction_col=prediction_col,
        p_value=p_value,
        drift_share=drift_share,
    )
    ev = summarize_evidently_snapshot(snapshot, prediction_col=prediction_col)
    passed = not (ev["dataset_drift"] or ev["prediction_drift"])
    return {
        "passed": passed,
        "control_reference_rows": len(control_reference),
        "control_sample_rows": len(control_current),
        "p_value_threshold": p_value,
        "drift_share_threshold": drift_share,
        "dataset_drift": ev["dataset_drift"],
        "prediction_drift": ev["prediction_drift"],
        "drifted_columns_count": ev["drifted_columns_count"],
        "drifted_columns_share": ev["drifted_columns_share"],
        "prediction_p_value": ev["prediction_p_value"],
    }


def run_champion_drift_check(
    mlflow_client: Any,
    s3: Any,
    *,
    day: str,
    model_name: str = MODEL_NAME,
    logs_bucket: str = LOGS_BUCKET,
    landing_bucket: str = LANDING_BUCKET,
    tracking_uri: str | None = None,
    pipeline: Any | None = None,
    feature_columns: list[str] | None = None,
    output_dir: Path | None = None,
    p_value: float = P_VALUE,
    drift_share: float = DRIFT_SHARE,
    min_records: int = MIN_DAILY_RECORDS,
    run_control: bool = False,
    min_recall_fraud: float = 0.70,
    min_f1_fraud: float = 0.70,
    min_matched_orders: int = 5,
    upload: bool = True,
) -> dict[str, Any]:
    """Run champion-referenced Evidently drift monitoring (HTML + JSON) for one UTC day."""
    version, ref_key, raw_reference = champion_reference(
        mlflow_client,
        s3,
        model_name=model_name,
        landing_bucket=landing_bucket,
    )
    champ_version = str(version.version)

    if pipeline is None:
        pipeline, feat_cols = load_champion_pipeline(version, tracking_uri=tracking_uri)
    else:
        feat_cols = list(feature_columns or FEATURE_COLUMNS)

    reference_scored = score_reference(pipeline, raw_reference, feat_cols)

    live_all = load_inference_logs(s3, logs_bucket, date=day)
    if live_all.empty:
        raise ValueError(
            f"No inference logs found under s3://{logs_bucket}/predictions/date={day}/"
        )

    if "model_version" not in live_all.columns:
        raise ValueError("Inference logs are missing 'model_version' column.")

    current = live_all[live_all["model_version"].astype(str) == champ_version].copy()
    if current.empty:
        found = sorted(live_all["model_version"].dropna().astype(str).unique().tolist())
        raise ValueError(
            f"No inference logs for champion model_version={champ_version!r} on {day} "
            f"(found versions: {found})"
        )

    numeric = [c for c in feat_cols if c in reference_scored.columns and c in current.columns]
    categorical = [
        c for c in CATEGORICAL_FEATURES if c in reference_scored.columns and c in current.columns
    ]

    prefix = f"drift-reports/date={day}/model_version={champ_version}"
    summary_key = f"{prefix}/summary-{day}.json"

    # Guardrail: require at least ``min_records`` daily champion records before statistical tests.
    if len(current) < min_records:
        summary: dict[str, Any] = {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": "insufficient_data",
            "day": day,
            "model_name": model_name,
            "champion_version": champ_version,
            "champion_run_id": str(version.run_id),
            "reference_key": f"s3://{landing_bucket}/{ref_key}",
            "reference_rows": len(reference_scored),
            "total_day_records": len(live_all),
            "champion_day_records": len(current),
            "min_daily_records": min_records,
            "filtered_out_other_versions": len(live_all) - len(current),
            "drift_share_threshold": drift_share,
            "p_value_threshold": p_value,
            "alert": False,
            "skipped_reason": (
                f"Only {len(current)} champion records on {day} (minimum required: {min_records})."
            ),
            "control_experiment": None,
            "evidently": None,
            "concept_drift": None,
            "artifacts": {
                "s3_html": None,
                "s3_json": None,
                "s3_summary": f"s3://{logs_bucket}/{summary_key}" if upload else None,
                "local_html": None,
                "local_json": None,
                "local_summary": None,
            },
        }
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            local_summary = out_dir / f"summary-{day}-v{champ_version}.json"
            summary["artifacts"]["local_summary"] = str(local_summary.resolve())
            local_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if upload:
            s3.put_object(
                Bucket=logs_bucket,
                Key=summary_key,
                Body=json.dumps(summary, indent=2).encode("utf-8"),
                ContentType="application/json",
            )
        return summary

    control_result: dict[str, Any] | None = None
    if run_control:
        control_result = run_control_experiment(
            reference_scored,
            numeric=numeric,
            categorical=categorical,
            sample_size=min_records,
            prediction_col=PREDICTION,
            p_value=p_value,
            drift_share=drift_share,
        )
        if not control_result["passed"]:
            raise RuntimeError(
                "No-drift control experiment failed (false positive detected on reference split): "
                f"{json.dumps(control_result)}"
            )

    snapshot = drift_report(
        reference_scored,
        current,
        numeric=numeric,
        categorical=categorical,
        prediction_col=PREDICTION,
        p_value=p_value,
        drift_share=drift_share,
    )
    evidently_summary = summarize_evidently_snapshot(snapshot, prediction_col=PREDICTION)
    evidently_json_str = snapshot.json()
    evidently_html_str = snapshot.get_html_str(as_iframe=False)

    outcomes = load_outcomes(s3, landing_bucket)
    concept_drift = evaluate_concept_drift(
        current,
        outcomes,
        min_recall_fraud=min_recall_fraud,
        min_f1_fraud=min_f1_fraud,
        min_matched_orders=min_matched_orders,
    )

    alert = bool(
        evidently_summary["dataset_drift"]
        or evidently_summary["prediction_drift"]
        or concept_drift["status"] == "drift"
    )

    html_key = f"{prefix}/evidently-{day}.html"
    json_key = f"{prefix}/evidently-{day}.json"

    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": "drift" if alert else "ok",
        "day": day,
        "model_name": model_name,
        "champion_version": champ_version,
        "champion_run_id": str(version.run_id),
        "reference_key": f"s3://{landing_bucket}/{ref_key}",
        "reference_rows": len(reference_scored),
        "total_day_records": len(live_all),
        "champion_day_records": len(current),
        "min_daily_records": min_records,
        "filtered_out_other_versions": len(live_all) - len(current),
        "drift_share_threshold": drift_share,
        "p_value_threshold": p_value,
        "alert": alert,
        "control_experiment": control_result,
        "evidently": evidently_summary,
        "concept_drift": concept_drift,
        "artifacts": {
            "s3_html": f"s3://{logs_bucket}/{html_key}" if upload else None,
            "s3_json": f"s3://{logs_bucket}/{json_key}" if upload else None,
            "s3_summary": f"s3://{logs_bucket}/{summary_key}" if upload else None,
            "local_html": None,
            "local_json": None,
            "local_summary": None,
        },
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        local_html = out_dir / f"drift-{day}-v{champ_version}.html"
        local_json = out_dir / f"drift-{day}-v{champ_version}.json"
        local_summary = out_dir / f"summary-{day}-v{champ_version}.json"
        local_html.write_text(evidently_html_str, encoding="utf-8")
        local_json.write_text(evidently_json_str, encoding="utf-8")
        summary["artifacts"]["local_html"] = str(local_html.resolve())
        summary["artifacts"]["local_json"] = str(local_json.resolve())
        summary["artifacts"]["local_summary"] = str(local_summary.resolve())
        local_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if upload:
        s3.put_object(
            Bucket=logs_bucket,
            Key=html_key,
            Body=evidently_html_str.encode("utf-8"),
            ContentType="text/html; charset=utf-8",
        )
        s3.put_object(
            Bucket=logs_bucket,
            Key=json_key,
            Body=evidently_json_str.encode("utf-8"),
            ContentType="application/json",
        )
        s3.put_object(
            Bucket=logs_bucket,
            Key=summary_key,
            Body=json.dumps(summary, indent=2).encode("utf-8"),
            ContentType="application/json",
        )

    return summary


def run_drift_check(
    client: Any,
    *,
    logs_bucket: str = LOGS_BUCKET,
    landing_bucket: str = LANDING_BUCKET,
    date: str | None = None,
    fallback_reference: Path | None = None,
    min_recall_fraud: float = 0.70,
    min_f1_fraud: float = 0.70,
    min_matched_orders: int = 5,
) -> dict[str, Any]:
    """Evaluate data + concept drift per model_version without MLflow (lightweight PSI mode)."""
    target_date = date or datetime.now(UTC).strftime("%Y-%m-%d")
    now_tag = datetime.now(UTC).strftime("%H%M%S")

    live_all = load_inference_logs(client, logs_bucket, date=date)
    outcomes = load_outcomes(client, landing_bucket)

    version_reports: dict[str, dict[str, Any]] = {}
    uploaded_keys: list[str] = []

    if not live_all.empty:
        if "model_version" not in live_all.columns:
            live_all["model_version"] = "unknown"
        live_all["model_version"] = live_all["model_version"].fillna("unknown").astype(str)

        for version, version_df in live_all.groupby("model_version", sort=True):
            ref_df, ref_source = load_reference_for_version(
                client,
                landing_bucket,
                str(version),
                fallback_path=fallback_reference,
            )
            data_drift = evaluate_data_drift(ref_df, version_df)
            concept_drift = evaluate_concept_drift(
                version_df,
                outcomes,
                min_recall_fraud=min_recall_fraud,
                min_f1_fraud=min_f1_fraud,
                min_matched_orders=min_matched_orders,
            )
            report = {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "date": target_date,
                "model_version": str(version),
                "reference_source": ref_source,
                "live_record_count": len(version_df),
                "prediction_summary": {
                    "predicted_fraud_rate": round(
                        float(version_df["is_fraud"].astype(bool).mean()), 6
                    )
                    if "is_fraud" in version_df.columns
                    else None,
                    "mean_fraud_probability": round(
                        float(version_df["fraud_probability"].astype(float).mean()), 6
                    )
                    if "fraud_probability" in version_df.columns
                    else None,
                },
                "data_drift": data_drift,
                "concept_drift": concept_drift,
            }
            version_reports[str(version)] = report

            key = f"drift-reports/date={target_date}/model_version={version}/report-{now_tag}.json"
            client.put_object(
                Bucket=logs_bucket,
                Key=key,
                Body=json.dumps(report, indent=2).encode("utf-8"),
                ContentType="application/json",
            )
            uploaded_keys.append(key)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "date": target_date,
        "total_live_records": len(live_all),
        "model_versions": sorted(version_reports.keys()),
        "uploaded_reports": uploaded_keys,
        "versions": {
            v: {
                "live_record_count": r["live_record_count"],
                "reference_source": r["reference_source"],
                "data_drift_status": r["data_drift"]["overall_status"],
                "max_psi": r["data_drift"]["max_psi"],
                "drifted_features": r["data_drift"]["drifted_features"],
                "concept_drift_status": r["concept_drift"]["status"],
                "matched_orders": r["concept_drift"]["matched_orders"],
            }
            for v, r in version_reports.items()
        },
    }
    summary_key = f"drift-reports/date={target_date}/summary-{now_tag}.json"
    client.put_object(
        Bucket=logs_bucket,
        Key=summary_key,
        Body=json.dumps(summary, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    summary["summary_key"] = summary_key
    return summary


def _build_s3_client() -> Any:
    import boto3
    from botocore.config import Config

    endpoint = (
        os.getenv("MINIO_ENDPOINT")
        or os.getenv("DRIFT_MINIO_ENDPOINT")
        or os.getenv("MLFLOW_S3_ENDPOINT_URL")
        or ""
    ).strip()
    if not endpoint:
        raise ValueError(
            "Set MINIO_ENDPOINT or DRIFT_MINIO_ENDPOINT (e.g. http://localhost:9000) to run drift monitor."
        )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=(
            os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("DRIFT_MINIO_ACCESS_KEY") or ""
        ).strip(),
        aws_secret_access_key=(
            os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv("DRIFT_MINIO_SECRET_KEY") or ""
        ).strip(),
        region_name=(os.getenv("AWS_DEFAULT_REGION") or "us-east-1").strip(),
        config=Config(
            signature_version="s3v4",
            connect_timeout=5,
            read_timeout=15,
            s3={"addressing_style": "path"},
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Champion-referenced Evidently AI data and concept drift monitor."
    )
    parser.add_argument(
        "--day",
        "--date",
        dest="day",
        default=None,
        help="UTC partition date YYYY-MM-DD under predictions/ (defaults to today UTC).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", ""),
        help="MLflow tracking URI (enables champion reference + Evidently HTML/JSON mode).",
    )
    parser.add_argument(
        "--model-name",
        default=os.getenv("MLFLOW_MODEL_NAME", MODEL_NAME),
    )
    parser.add_argument(
        "--logs-bucket",
        default=os.getenv("INFERENCE_LOG_BUCKET", LOGS_BUCKET),
    )
    parser.add_argument(
        "--landing-bucket",
        default=os.getenv("ORDERS_LANDING_BUCKET", LANDING_BUCKET),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional local directory to also save Evidently HTML and JSON reports.",
    )
    parser.add_argument(
        "--fallback-reference",
        type=Path,
        default=Path(os.getenv("FRAUD_REFERENCE_DATA", "/app/data/raw/fraud_train.csv")),
    )
    parser.add_argument("--p-value", type=float, default=P_VALUE)
    parser.add_argument("--drift-share", type=float, default=DRIFT_SHARE)
    parser.add_argument(
        "--min-records",
        type=int,
        default=MIN_DAILY_RECORDS,
        help="Minimum daily champion records required before running statistical drift tests.",
    )
    parser.add_argument(
        "--control-check",
        action="store_true",
        help="Run a no-drift negative-control check on a reference split before evaluating live data.",
    )
    parser.add_argument("--min-recall", type=float, default=0.70)
    parser.add_argument("--min-f1", type=float, default=0.70)
    parser.add_argument("--min-matched", type=int, default=5)
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 2 when dataset, prediction, or concept drift alert triggers.",
    )
    args = parser.parse_args(argv)

    s3_client = _build_s3_client()
    tracking_uri = (args.tracking_uri or "").strip()

    if tracking_uri:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(tracking_uri)
        mlflow_client = MlflowClient(tracking_uri=tracking_uri)
        day = args.day or datetime.now(UTC).strftime("%Y-%m-%d")
        summary = run_champion_drift_check(
            mlflow_client,
            s3_client,
            day=day,
            model_name=args.model_name,
            logs_bucket=args.logs_bucket,
            landing_bucket=args.landing_bucket,
            tracking_uri=tracking_uri,
            output_dir=args.output_dir,
            p_value=args.p_value,
            drift_share=args.drift_share,
            min_records=args.min_records,
            run_control=args.control_check,
            min_recall_fraud=args.min_recall,
            min_f1_fraud=args.min_f1,
            min_matched_orders=args.min_matched,
        )
        print(json.dumps(summary, indent=2))
        if args.fail_on_drift and summary["alert"]:
            return 2
        return 0

    summary = run_drift_check(
        s3_client,
        logs_bucket=args.logs_bucket,
        landing_bucket=args.landing_bucket,
        date=args.day,
        fallback_reference=args.fallback_reference,
        min_recall_fraud=args.min_recall,
        min_f1_fraud=args.min_f1,
        min_matched_orders=args.min_matched,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
