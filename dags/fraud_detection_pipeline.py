"""End-to-end Airflow 3 MLOps pipeline for fraud_detection.

Flow:
    prepare_run_dir
        -> validate_data (DockerOperator)
        -> preprocess    (DockerOperator)
        -> train         (DockerOperator)
        -> evaluate      (DockerOperator + MLflow logging)
        -> quality_gate  (@task.branch: checks recall_fraud & f1_fraud)
            ├── predict (DockerOperator) -> publish_summary
            └── reject_model
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import Param, dag, task
from docker.types import Mount
from datetime import timedelta
from airflow.timetables.trigger import CronTriggerTimetable

PIPELINE_IMAGE = "fraud-detection-pipeline:latest"
DOCKER_NETWORK = "minio-playground_default"
PIPELINE_VOLUME = "minio-playground_pipeline-data"
PIPELINE_MOUNT = Mount(target="/pipeline-data", source=PIPELINE_VOLUME, type="volume")
CONFIG_PATH = "configs/train.yaml"


def _safe_run_key(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", run_id)


def _docker_stage(task_id: str, stage: str, extra_args: str = "") -> DockerOperator:
    work_dir = "{{ ti.xcom_pull(task_ids='prepare_run_dir') }}"
    cmd = (
        f"python -m fraud_detection.pipeline {stage} "
        f"--config {CONFIG_PATH} --work-dir {work_dir}"
    )
    if extra_args:
        cmd = f"{cmd} {extra_args}"

    return DockerOperator(
        task_id=task_id,
        image=PIPELINE_IMAGE,
        command=cmd,
        docker_url="unix://var/run/docker.sock",
        network_mode=DOCKER_NETWORK,
        mounts=[PIPELINE_MOUNT],
        mount_tmp_dir=False,
        auto_remove="force",
        environment={
            "MLFLOW_TRACKING_URI": "http://mlflow:5000",
        },
    )


@dag(
    dag_id="fraud_detection_pipeline",
    schedule=CronTriggerTimetable("0 3 2 * *", timezone="UTC", run_immediately=timedelta(0)),
    max_active_runs=1,
    tags=["mlops", "fraud-detection"],
    params={
        "min_recall_fraud": Param(0.70, type="number", minimum=0.0, maximum=1.0),
        "min_f1_fraud": Param(0.70, type="number", minimum=0.0, maximum=1.0),
    },
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
        "execution_timeout": timedelta(minutes=20),
    },
)
def fraud_detection_pipeline():
    @task
    def prepare_run_dir(dag_run=None) -> str:
        run_key = _safe_run_key(dag_run.run_id)
        work_dir = Path("/pipeline-data") / "fraud_detection" / run_key
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"Prepared shared run directory: {work_dir}")
        return str(work_dir)

    validate_data = _docker_stage("validate_data", "validate")
    preprocess = _docker_stage("preprocess", "preprocess")
    train = _docker_stage("train", "train")
    evaluate = _docker_stage(
        "evaluate",
        "evaluate",
        extra_args="--run-name airflow-{{ run_id | replace(':', '-') | replace('+', '-') }}",
    )

    @task.branch
    def quality_gate(work_dir: str, params=None) -> str:
        metrics_file = Path(work_dir) / "metrics.json"
        payload = json.loads(metrics_file.read_text(encoding="utf-8"))
        metrics = payload["metrics"]

        min_recall = float(params["min_recall_fraud"])
        min_f1 = float(params["min_f1_fraud"])
        recall = float(metrics.get("recall_fraud", 0.0))
        f1 = float(metrics.get("f1_fraud", 0.0))

        print(
            f"Quality gate check: recall_fraud={recall:.4f} (min={min_recall}), "
            f"f1_fraud={f1:.4f} (min={min_f1}), pr_auc={metrics.get('pr_auc')}"
        )
        if recall >= min_recall and f1 >= min_f1:
            print("PASSED quality gate -> proceeding to batch prediction.")
            return "predict"
        print("FAILED quality gate -> skipping prediction.")
        return "reject_model"

    predict = _docker_stage("predict", "predict")

    @task
    def publish_summary(work_dir: str) -> dict:
        metrics = json.loads((Path(work_dir) / "metrics.json").read_text(encoding="utf-8"))
        pred = json.loads((Path(work_dir) / "prediction_summary.json").read_text(encoding="utf-8"))
        summary = {
            "status": "approved_and_predicted",
            "work_dir": work_dir,
            "mlflow_run_id": metrics.get("mlflow_run_id"),
            "f1_fraud": metrics["metrics"]["f1_fraud"],
            "recall_fraud": metrics["metrics"]["recall_fraud"],
            "pr_auc": metrics["metrics"].get("pr_auc"),
            "predicted_fraud_count": pred["predicted_fraud_count"],
            "test_rows": pred["test_rows"],
            "submission_path": pred["submission_path"],
        }
        print(f"Pipeline completed successfully: {json.dumps(summary, indent=2)}")
        return summary

    @task
    def reject_model(work_dir: str) -> dict:
        metrics = json.loads((Path(work_dir) / "metrics.json").read_text(encoding="utf-8"))
        print(f"Model rejected by quality gate. Metrics: {json.dumps(metrics['metrics'], indent=2)}")
        return {"status": "rejected", "metrics": metrics["metrics"]}

    run_dir = prepare_run_dir()
    run_dir >> validate_data >> preprocess >> train >> evaluate
    branch = quality_gate(run_dir)
    evaluate >> branch
    branch >> predict >> publish_summary(run_dir)
    branch >> reject_model(run_dir)


fraud_detection_pipeline()
