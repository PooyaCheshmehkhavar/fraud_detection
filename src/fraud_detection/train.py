"""CLI training entrypoint with DVC + MLflow experiment tracking."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_detection.model import build_model
from fraud_detection.preprocessing import prepare_splits


def _flatten_dict(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def _read_dvc_md5(data_path: Path) -> str | None:
    dvc_file = Path(f"{data_path}.dvc")
    if not dvc_file.exists():
        return None
    try:
        content = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
        outs = content.get("outs") or []
        if outs and isinstance(outs[0], dict):
            return outs[0].get("md5")
    except (OSError, yaml.YAMLError, AttributeError):
        return None
    return None


def _get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _compute_scores(model: Any, X_val: pd.DataFrame) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        with contextlib.suppress(AttributeError, NotImplementedError, ValueError):
            return model.predict_proba(X_val)[:, 1]
    if hasattr(model, "decision_function"):
        with contextlib.suppress(AttributeError, NotImplementedError, ValueError):
            return model.decision_function(X_val)
    return None


def train_from_config(config_path: Path, run_name_override: str | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    data_cfg = cfg.get("data", {})
    preprocess_cfg = cfg.get("preprocessing", {})
    model_cfg = cfg.get("model", {})
    output_cfg = cfg.get("outputs", {})
    tracking_cfg = cfg.get("tracking", {})

    train_path = Path(data_cfg.get("train_path", "data/raw/fraud_train.csv"))
    test_path_raw = data_cfg.get("test_path")
    test_path = Path(test_path_raw) if test_path_raw else None
    target_col = str(data_cfg.get("target_column", "Class"))
    test_size = float(data_cfg.get("val_size", 0.2))
    random_state = int(data_cfg.get("random_state", 42))
    stratify = bool(data_cfg.get("stratify", False))

    model_out = Path(output_cfg.get("model_path", "models/model.joblib"))
    metrics_out = Path(output_cfg.get("metrics_path", "reports/metrics.json"))
    report_out = Path(output_cfg.get("report_path", "reports/classification_report.txt"))
    submission_out = Path(output_cfg.get("submission_path", "reports/submission.csv"))

    model_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    splits = prepare_splits(
        train_df,
        target_col=target_col,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
        outlier_cfg=preprocess_cfg.get("outlier_removal", {}),
    )

    scaling_enabled = bool(preprocess_cfg.get("scaling", {}).get("enabled", False))
    pipeline = build_model(model_cfg=model_cfg, scaling_enabled=scaling_enabled)
    pipeline.fit(splits.X_train, splits.y_train)

    y_pred = pipeline.predict(splits.X_val)
    y_score = _compute_scores(pipeline, splits.X_val)

    tn, fp, fn, tp = confusion_matrix(splits.y_val, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, float] = {
        "f1_weighted": float(f1_score(splits.y_val, y_pred, average="weighted")),
        "f1_fraud": float(f1_score(splits.y_val, y_pred, pos_label=1, zero_division=0)),
        "precision_fraud": float(
            precision_score(splits.y_val, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_fraud": float(recall_score(splits.y_val, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(splits.y_val, y_pred)),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    if y_score is not None and len(np.unique(splits.y_val)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(splits.y_val, y_score))
        metrics["pr_auc"] = float(average_precision_score(splits.y_val, y_score))

    # Save local outputs for DVC
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": splits.feature_columns,
            "target_column": target_col,
            "config": cfg,
        },
        model_out,
    )

    metrics_payload = {
        "metrics": metrics,
        "dataset": splits.stats,
    }
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    cls_report = classification_report(splits.y_val, y_pred, digits=4)
    report_out.write_text(cls_report, encoding="utf-8")

    submission_created = False
    if test_path and test_path.exists():
        test_df = pd.read_csv(test_path)
        test_preds = pipeline.predict(test_df[splits.feature_columns])
        submission_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({target_col: test_preds}).to_csv(submission_out, index=False)
        submission_created = True

    # Log to MLflow (artifacts go to MinIO via MLflow server artifact proxy)
    tracking_env = os.getenv("MLFLOW_TRACKING_ENABLED")
    if tracking_env is not None:
        tracking_enabled = tracking_env.strip().lower() in {"1", "true", "yes"}
    else:
        tracking_enabled = bool(tracking_cfg.get("enabled", True))
    run_id = None
    if tracking_enabled:
        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            tracking_cfg.get("uri", "http://127.0.0.1:5001"),
        )
        experiment_name = str(tracking_cfg.get("experiment", "fraud-detection"))
        run_name = run_name_override or tracking_cfg.get("run_name")

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        tags: dict[str, str] = {
            "source_repo": "Data-Science-Assignments/ML/fraud_detection",
            "model_type": str(model_cfg.get("type", "svc")),
            "data_path": str(train_path),
            "data_md5": hashlib.md5(train_path.read_bytes(), usedforsecurity=False).hexdigest(),
        }
        if git_sha := _get_git_commit():
            tags["git_commit"] = git_sha
        if train_md5 := _read_dvc_md5(train_path):
            tags["dvc_train_md5"] = train_md5

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            mlflow.set_tags(tags)

            flat_params = _flatten_dict(
                {
                    "data": data_cfg,
                    "preprocessing": preprocess_cfg,
                    "model": model_cfg,
                }
            )
            flat_params.update({f"dataset.{k}": v for k, v in splits.stats.items()})
            mlflow.log_params({k: str(v) for k, v in flat_params.items()})
            mlflow.log_metrics(metrics)

            mlflow.log_artifact(str(config_path), artifact_path="config")
            mlflow.log_artifact(str(model_out), artifact_path="model")
            mlflow.log_artifact(str(metrics_out), artifact_path="reports")
            mlflow.log_artifact(str(report_out), artifact_path="reports")
            if submission_created:
                mlflow.log_artifact(str(submission_out), artifact_path="reports")

    print(f"Validation f1_weighted: {metrics['f1_weighted']:.6f}")
    print(
        f"Validation f1_fraud:    {metrics['f1_fraud']:.6f} (precision={metrics['precision_fraud']:.4f}, recall={metrics['recall_fraud']:.4f})"
    )
    if "roc_auc" in metrics:
        print(f"Validation roc_auc:     {metrics['roc_auc']:.6f} | pr_auc: {metrics['pr_auc']:.6f}")
    print(f"Saved model:            {model_out}")
    print(f"Saved metrics:          {metrics_out}")
    if submission_created:
        print(f"Saved submission:       {submission_out}")
    if run_id:
        print(f"MLflow run_id:          {run_id}")

    return {"metrics": metrics, "dataset": splits.stats, "run_id": run_id}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection model and log to MLflow.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train.yaml"),
        help="Path to YAML training configuration.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional MLflow run name override.",
    )
    args = parser.parse_args()
    train_from_config(config_path=args.config, run_name_override=args.run_name)


if __name__ == "__main__":
    main()
