"""Modular stage CLI for the Airflow fraud_detection pipeline.

Each stage reads its inputs from and writes its outputs to a shared run
directory (e.g. /pipeline-data/<run_key>), keeping large artifacts off XCom.

Subcommands:
    python -m fraud_detection.pipeline validate   --config configs/train.yaml --work-dir ...
    python -m fraud_detection.pipeline preprocess --config configs/train.yaml --work-dir ...
    python -m fraud_detection.pipeline train      --config configs/train.yaml --work-dir ...
    python -m fraud_detection.pipeline evaluate   --config configs/train.yaml --work-dir ...
    python -m fraud_detection.pipeline predict    --config configs/train.yaml --work-dir ...
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
from typing import Any

import joblib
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


def _load_cfg(config_path: Path) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _flatten_dict(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def _compute_scores(model: Any, X: pd.DataFrame) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        with contextlib.suppress(AttributeError, NotImplementedError, ValueError):
            return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        with contextlib.suppress(AttributeError, NotImplementedError, ValueError):
            return model.decision_function(X)
    return None


def cmd_validate(cfg: dict[str, Any], work_dir: Path) -> None:
    data_cfg = cfg.get("data", {})
    train_path = Path(data_cfg.get("train_path", "data/raw/fraud_train.csv"))
    test_path_raw = data_cfg.get("test_path")
    test_path = Path(test_path_raw) if test_path_raw else None
    target_col = str(data_cfg.get("target_column", "Class"))

    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")

    train_df = pd.read_csv(train_path)
    if train_df.empty:
        raise ValueError("Training dataset is empty.")
    if target_col not in train_df.columns:
        raise ValueError(f"Target column {target_col!r} missing from {train_path}.")
    if train_df[target_col].isna().any():
        raise ValueError(f"Target column {target_col!r} contains null values.")

    classes = sorted(set(train_df[target_col].dropna().astype(int).tolist()))
    if classes != [0, 1]:
        raise ValueError(f"Expected binary target classes [0, 1], found {classes}.")

    feature_cols = [c for c in train_df.columns if c != target_col]
    report: dict[str, Any] = {
        "status": "valid",
        "train_path": str(train_path),
        "train_rows": len(train_df),
        "num_features": len(feature_cols),
        "fraud_count": int((train_df[target_col] == 1).sum()),
        "null_cells_train": int(train_df.isna().sum().sum()),
    }

    if test_path and test_path.exists():
        test_df = pd.read_csv(test_path)
        missing_cols = [c for c in feature_cols if c not in test_df.columns]
        if missing_cols:
            raise ValueError(f"Test dataset is missing feature columns: {missing_cols}")
        report["test_path"] = str(test_path)
        report["test_rows"] = len(test_df)

    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / "validation_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[validate] OK -> {json.dumps(report)}")


def cmd_preprocess(cfg: dict[str, Any], work_dir: Path) -> None:
    data_cfg = cfg.get("data", {})
    preprocess_cfg = cfg.get("preprocessing", {})

    train_path = Path(data_cfg.get("train_path", "data/raw/fraud_train.csv"))
    target_col = str(data_cfg.get("target_column", "Class"))
    test_size = float(data_cfg.get("val_size", 0.2))
    random_state = int(data_cfg.get("random_state", 42))
    stratify = bool(data_cfg.get("stratify", True))

    train_df = pd.read_csv(train_path)
    splits = prepare_splits(
        train_df,
        target_col=target_col,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
        outlier_cfg=preprocess_cfg.get("outlier_removal", {}),
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    train_out = splits.X_train.copy()
    train_out[target_col] = splits.y_train.values
    val_out = splits.X_val.copy()
    val_out[target_col] = splits.y_val.values

    train_out.to_csv(work_dir / "train_split.csv", index=False)
    val_out.to_csv(work_dir / "val_split.csv", index=False)

    meta = {
        "target_column": target_col,
        "feature_columns": splits.feature_columns,
        "stats": splits.stats,
    }
    (work_dir / "preprocess_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[preprocess] OK -> stats={json.dumps(splits.stats)}")


def cmd_train(cfg: dict[str, Any], work_dir: Path) -> None:
    preprocess_cfg = cfg.get("preprocessing", {})
    model_cfg = cfg.get("model", {})

    meta = json.loads((work_dir / "preprocess_meta.json").read_text(encoding="utf-8"))
    target_col = meta["target_column"]
    feature_cols = meta["feature_columns"]

    train_df = pd.read_csv(work_dir / "train_split.csv")
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    scaling_enabled = bool(preprocess_cfg.get("scaling", {}).get("enabled", False))
    pipeline = build_model(model_cfg=model_cfg, scaling_enabled=scaling_enabled)
    pipeline.fit(X_train, y_train)

    model_path = work_dir / "model.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": feature_cols,
            "target_column": target_col,
            "config": cfg,
        },
        model_path,
    )
    print(f"[train] OK -> type={model_cfg.get('type')} rows={len(train_df)} saved={model_path}")


def cmd_evaluate(
    cfg: dict[str, Any], work_dir: Path, config_path: Path, run_name: str | None
) -> None:
    meta = json.loads((work_dir / "preprocess_meta.json").read_text(encoding="utf-8"))
    target_col = meta["target_column"]
    feature_cols = meta["feature_columns"]

    artifact = joblib.load(work_dir / "model.joblib")
    pipeline = artifact["pipeline"]

    val_df = pd.read_csv(work_dir / "val_split.csv")
    X_val = val_df[feature_cols]
    y_val = val_df[target_col]

    y_pred = pipeline.predict(X_val)
    y_score = _compute_scores(pipeline, X_val)

    tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, float] = {
        "f1_weighted": round(float(f1_score(y_val, y_pred, average="weighted")), 6),
        "f1_fraud": round(float(f1_score(y_val, y_pred, pos_label=1, zero_division=0)), 6),
        "precision_fraud": round(
            float(precision_score(y_val, y_pred, pos_label=1, zero_division=0)), 6
        ),
        "recall_fraud": round(float(recall_score(y_val, y_pred, pos_label=1, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y_val, y_pred)), 6),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    if y_score is not None and len(np.unique(y_val)) == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_val, y_score)), 6)
        metrics["pr_auc"] = round(float(average_precision_score(y_val, y_score)), 6)

    cls_report = classification_report(y_val, y_pred, digits=4)
    report_path = work_dir / "classification_report.txt"
    report_path.write_text(cls_report, encoding="utf-8")

    mlflow_run_id: str | None = None
    tracking_cfg = cfg.get("tracking", {})
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if bool(tracking_cfg.get("enabled", True)) and tracking_uri:
        try:
            import mlflow

            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(str(tracking_cfg.get("experiment", "fraud-detection")))
            with mlflow.start_run(run_name=run_name or tracking_cfg.get("run_name")) as run:
                mlflow_run_id = run.info.run_id
                mlflow.set_tags(
                    {
                        "orchestrator": "airflow",
                        "model_type": str(cfg.get("model", {}).get("type", "svc")),
                    }
                )
                flat_params = _flatten_dict(
                    {
                        "data": cfg.get("data", {}),
                        "preprocessing": cfg.get("preprocessing", {}),
                        "model": cfg.get("model", {}),
                    }
                )
                flat_params.update({f"dataset.{k}": v for k, v in meta["stats"].items()})
                mlflow.log_params({k: str(v) for k, v in flat_params.items()})
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(config_path), artifact_path="config")
                mlflow.log_artifact(str(work_dir / "model.joblib"), artifact_path="model")
                mlflow.log_artifact(str(report_path), artifact_path="reports")
        except Exception as exc:  # noqa: BLE001
            print(f"[evaluate] WARN: MLflow logging skipped ({type(exc).__name__}: {exc})")

    payload = {
        "metrics": metrics,
        "dataset": meta["stats"],
        "mlflow_run_id": mlflow_run_id,
    }
    metrics_path = work_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[evaluate] OK -> {json.dumps(metrics)} mlflow_run_id={mlflow_run_id}")


def cmd_predict(cfg: dict[str, Any], work_dir: Path) -> None:
    data_cfg = cfg.get("data", {})
    test_path_raw = data_cfg.get("test_path", "data/raw/fraud_test.csv")
    test_path = Path(test_path_raw)
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found for batch prediction: {test_path}")

    artifact = joblib.load(work_dir / "model.joblib")
    pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_columns"]
    target_col = artifact["target_column"]

    test_df = pd.read_csv(test_path)
    preds = pipeline.predict(test_df[feature_cols])

    submission_path = work_dir / "submission.csv"
    pd.DataFrame({target_col: preds}).to_csv(submission_path, index=False)

    fraud_pred_count = int((np.asarray(preds) == 1).sum())
    summary = {
        "test_rows": len(test_df),
        "predicted_fraud_count": fraud_pred_count,
        "predicted_fraud_rate": round(fraud_pred_count / max(len(test_df), 1), 6),
        "submission_path": str(submission_path),
    }
    (work_dir / "prediction_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[predict] OK -> {json.dumps(summary)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Modular fraud_detection pipeline CLI.")
    parser.add_argument(
        "stage",
        choices=["validate", "preprocess", "train", "evaluate", "predict"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train.yaml"),
        help="Path to YAML training configuration.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Shared run directory for intermediate artifacts.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional MLflow run name for the evaluate stage.",
    )
    args = parser.parse_args()
    cfg = _load_cfg(args.config)

    if args.stage == "validate":
        cmd_validate(cfg, args.work_dir)
    elif args.stage == "preprocess":
        cmd_preprocess(cfg, args.work_dir)
    elif args.stage == "train":
        cmd_train(cfg, args.work_dir)
    elif args.stage == "evaluate":
        cmd_evaluate(cfg, args.work_dir, args.config, args.run_name)
    elif args.stage == "predict":
        cmd_predict(cfg, args.work_dir)


if __name__ == "__main__":
    main()
