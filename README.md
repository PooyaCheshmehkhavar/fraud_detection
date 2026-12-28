# Credit Card Fraud Detection — From Notebook to Production (MLOps)

An end-to-end MLOps engineering repository (`v1.0.0`) that takes a credit-card fraud detection model from an exploratory Jupyter notebook to a reproducible, CI/CD-gated, Kubernetes-deployed, fully observable, and drift-monitored production system.

The model classifies 30-feature credit-card transactions (`Time`, `V1`–`V28`, `Amount`) into legitimate (`0`) vs. fraudulent (`1`) using a leak-free preprocessing pipeline and a linear `SVC` baseline (`f1_fraud = 0.9367`, `recall_fraud = 1.0000`, `roc_auc = 0.9999`, `pr_auc = 0.9979`).

---

## MLOps Engineering Journey (Notebook -> Production)

This repository is structured to reflect each stage of moving an ML system into production:

1. **Modular Python Package & Configuration Management** (`src/fraud_detection/`, `configs/train.yaml`)
   - Refactored notebook code into testable modules (`preprocessing.py`, `model.py`, `train.py`, `pipeline.py`).
   - Replaced ad-hoc preprocessing with leak-free `train_only` IQR outlier filtering on non-fraud transactions.
   - Externalized data splits, preprocessing options, and model hyperparameters into `configs/train.yaml`.
2. **Data & Pipeline Versioning (DVC + MinIO S3)** (`dvc.yaml`, `dvc.lock`, `data/raw/*.dvc`, `minio/`)
   - Versioned raw datasets (`fraud_train.csv`, `fraud_test.csv`) with DVC backed by a MinIO S3 remote (`s3://dvc-store/orders-project`) using least-privilege IAM policies.
   - Locked pipeline inputs, code, parameters, and metrics (`reports/metrics.json`) for deterministic reproduction via `dvc repro`.
3. **One Data Contract, Three Checkpoints** (`src/fraud_detection/schema.py`, `validate.py`, `schemas.py`, `pipeline.py`)
   - All feature names (`Time`, `V1`–`V28`, `Amount`), allowed binary labels (`{0, 1}`), and valid numeric bounds (`RANGES`) live in a single source of truth: `src/fraud_detection/schema.py`.
   - That exact same contract is enforced at **three independent checkpoints**:
     1. **FastAPI serving (`schemas.py`):** Every `/predict` and `/predict/batch` request validates fields against `schema.RANGES` (`extra="forbid"`, `allow_inf_nan=False`).
     2. **CI model job (`poetry run model-validate`):** Pulls snapshots from MinIO via DVC and validates `fraud_train.csv` and `fraud_test.csv` before triggering retraining.
     3. **Monthly Airflow pipeline (`validate_data`):** Validates every fresh batch inside `DockerOperator` before `preprocess` and `train` can run.
4. **Experiment Tracking & Artifact Storage (MLflow + PostgreSQL + MinIO)** (`Dockerfile.mlflow`, `docker-compose.yaml`)
   - Dedicated PostgreSQL backend store (`mlflow-postgres`) for experiment metadata and MinIO (`s3://mlflow-artifacts`) for model & report artifacts behind the MLflow server artifact proxy.
   - Automatic logging of flattened YAML configs, dataset statistics, Git SHA, DVC data MD5, validation metrics (`f1_fraud`, `recall_fraud`, `precision_fraud`, `f1_weighted`, `roc_auc`, `pr_auc`, confusion matrix), `model.joblib`, and `classification_report.txt`.
5. **Automated Training & Evaluation Orchestration (Airflow 3 + MLflow)** (`dags/fraud_detection_pipeline.py`, `Dockerfile.pipeline`)
   - Fully automated, scheduled, container-isolated validation, training, evaluation, quality-gating, and batch inference lifecycle.
6. **Production Serving & Idempotent Pipeline API (FastAPI + Uvicorn)** (`src/fraud_detection/api.py`, `idempotency.py`, `Dockerfile.api`)
   - FastAPI service with full `lifespan` startup/shutdown management, live/batch inference, single-request pipeline execution, SQLite WAL `Idempotency-Key` guarantees, and MLflow Model Registry `@champion` loading via `MLFLOW_MODEL_URI`.
7. **Continuous Integration & Tamper-Resistant Quality Gate (GitHub Actions)** (`.github/workflows/ci.yml`, `.github/workflows/cd.yml`, `src/fraud_detection/compare_metrics.py`)
   - Automated Poetry lock validation, Ruff lint/format checks, self-contained `pytest` suite, baseline-vs-candidate model quality gate, and Trivy-scanned GHCR release CD.
8. **Kubernetes Deployment on Minikube (`k8s/`)** (`namespace-external.yaml`, `pod.yaml`, `deployment.yaml`, `service.yaml`, `hpa.yaml`, `drift-monitor-cronjob.yaml`)
   - Isolated `fraud-detection` namespace enforced with Pod Security Admission (`pod-security.kubernetes.io/enforce: restricted`, `warn: restricted`) and `ExternalName` DNS aliases (`mlflow`, `minio` → `host.minikube.internal`) so external MLflow/MinIO services stay outside the cluster.
   - Digest-pinned non-root (`USER 10001`, SUID-free) `fraud-api` workloads (`WEB_CONCURRENCY=1`, `200m/256Mi` requests, `500m/512Mi` limits) with Pod/Container `securityContext` (`runAsNonRoot`, `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`, `drop: ["ALL"]`, `readOnlyRootFilesystem: true`), `imagePullSecrets` (`ghcr-pull-secret`), zero-downtime `RollingUpdate` (`maxSurge: 2`, `maxUnavailable: 0`, `minReadySeconds: 5`), coordinated probes, `preStop` graceful-drain hook, `ClusterIP` `Service`, and CPU-based `HorizontalPodAutoscaler` (`2–6` replicas at `60%` target CPU utilization).
9. **Production Observability (Prometheus + Grafana on Kubernetes)** (`src/fraud_detection/metrics.py`, `k8s/monitoring/`)
   - Low-cardinality Prometheus metrics (`fraud_api_requests_total`, `fraud_api_request_duration_seconds`, `fraud_api_requests_in_flight`, `fraud_api_prediction_probability`, `fraud_api_inference_records_total`) keyed strictly by FastAPI route template (`route.path` / `"unmatched"`) and bounded `model_version`, exposed at `GET /metrics` (`include_in_schema=False`).
   - Per-pod Prometheus scraping via Kubernetes pod service discovery (`prometheus.io/scrape`, `port`, `path`) so counters remain monotonic per pod rather than jumping across load-balanced Service hits.
   - Kustomize-managed Prometheus + Grafana stack (`k8s/monitoring/`) with pre-provisioned datasource and dashboard (`dashboards/fraud-api.json`) tracking traffic rate, 5xx error rate, p95/p99 latency, in-flight requests, prediction probability distribution, and inference log delivery (`uploaded` / `dropped` / `failed`).
10. **Asynchronous Inference Logging & Least-Privilege MinIO IAM** (`src/fraud_detection/inference_logs.py`, `minio/api-logger-policy.json`, `minio/drift-monitor-policy.json`)
    - Decoupled from the request path: `/predict` and `/predict/batch` enqueue records via non-blocking `queue.Queue.put_nowait` and return immediately; a background thread batches and uploads JSON Lines files under `s3://inference-logs/predictions/date=YYYY-MM-DD/<pod>-<HHMMSSffffff>.jsonl` containing features, `order_id`, `model_version`, `fraud_probability`, and `is_fraud`.
    - Strict MinIO IAM separation: `api-logger` has write-only `s3:PutObject` on `inference-logs/predictions/*` (no list/read/delete), while `drift-monitor` has read-only access to `inference-logs/predictions/*` and `orders-landing/*` and write-only `s3:PutObject` on `inference-logs/drift-reports/*`.
11. **Champion-Referenced Drift Monitoring, Airflow Automation & Immediate Alerting** (`src/fraud_detection/drift.py`, `src/fraud_detection/alerting.py`, `dags/drift_monitoring_dag.py`)
    - Resolves the active MLflow `@champion` model version, loads the exact training snapshot recorded in its `data_path` tag, verifies integrity via `data_md5` (or `data_sha256`), scores the reference once with the champion model to build `fraud_probability`, and filters daily live logs strictly to `model_version == champion.version` (safe during rolling updates).
    - Runs **Evidently AI (`0.7.23`)** (`DataDriftPreset` with KS test + `ValueDrift` on `fraud_probability`) to generate both interactive **HTML** and **JSON** reports, and joins live `order_id`s with delayed ground truth in `orders-landing/outcomes/` to measure **concept drift** (precision, recall, F1, accuracy).
    - Enforces three false-positive guardrails (**≥30%** drifted-column threshold `DRIFT_SHARE=0.3`, minimum **500** daily champion records `MIN_DAILY_RECORDS=500`, and an automated **no-drift control experiment** `--control-check`) inside a daily Airflow 3 DAG (`fraud_drift_monitoring`) with immediate alerting for both drift detection and monitoring pipeline failures.

---

## Automated Airflow 3 <-> MLflow Cycle

The core retraining and evaluation workflow is automated by the `fraud_detection_pipeline` DAG in `dags/fraud_detection_pipeline.py`, running on an Airflow 3 cluster (`LocalExecutor`, separate `airflow-db` PostgreSQL instance) alongside MLflow and MinIO.

```text
Cron Schedule (2nd of every month, 03:00 UTC, max_active_runs=1)
        │
        ▼
  prepare_run_dir          (creates isolated /pipeline-data/fraud_detection/<run_key>)
        │
        ▼
  validate_data            [DockerOperator] schema, nulls, binary class [0, 1] checks
        │
        ▼
  preprocess               [DockerOperator] stratified split + train_only IQR filtering
        │
        ▼
  train                    [DockerOperator] fits scikit-learn Pipeline -> model.joblib
        │
        ▼
  evaluate                 [DockerOperator] computes metrics + logs run, params, metrics,
        │                   config, classification report & model.joblib to MLflow
        ▼
  quality_gate             [@task.branch] enforces recall_fraud >= 0.70 AND f1_fraud >= 0.70
       / \
  PASS/   \FAIL
     ▼     ▼
  predict  reject_model    (predict runs [DockerOperator] batch inference -> submission.csv)
     │
     ▼
  publish_summary          (returns compact JSON metadata + MLflow run_id)
```

### What Is Specifically Automated
- **Scheduled Retraining & Concurrency Control:** Runs automatically on the 2nd of every month at `03:00 UTC` via `CronTriggerTimetable`, capped at `max_active_runs=1`, with automatic retries (`retries=2`, `retry_delay=5m`) and `execution_timeout=20m`.
- **Automated Pre-Training Data Validation:** The first containerized stage (`validate_data`) checks dataset presence, non-emptiness, target column (`Class`) integrity and null-freeness, strict binary labels `[0, 1]`, and feature-column alignment between train and test exports—blocking bad data from ever reaching `preprocess` or `train`.
- **Environment Isolation via `DockerOperator`:** Every ML stage (`validate`, `preprocess`, `train`, `evaluate`, `predict`) executes in its own ephemeral container built from `Dockerfile.pipeline`, isolating ML library dependencies from Airflow's runtime.
- **Zero DataFrames in XCom:** Intermediate splits, `model.joblib`, metrics, and predictions are stored on a shared Docker volume (`pipeline-data`) under a per-run directory; only small file paths and summary metadata pass through XCom.
- **Automated MLflow Tracking:** The `evaluate` stage connects directly to `http://mlflow:5000` over the internal Docker network, tagging every run with `orchestrator=airflow` and `airflow-<run_id>`, and uploading the config, trained model, and classification report to MinIO via MLflow.
- **Automated Quality Branching:** Models failing `min_recall_fraud` or `min_f1_fraud` thresholds are routed to `reject_model`, preventing bad models from generating downstream predictions.

---

## Daily Drift Monitoring & Immediate Alerting (Airflow 3 + Evidently AI)

Live data drift, prediction drift, and concept drift are monitored daily by the `fraud_drift_monitoring` DAG (`dags/drift_monitoring_dag.py`):

```text
Cron Schedule (Daily, 01:00 UTC — evaluates yesterday's completed UTC partition)
        │
        ▼
  prepare_drift_run          (creates /pipeline-data/drift/<day>_<run_id>)
        │
        ▼
  preflight_services         (checks MLflow & MinIO health; fails fast + alerts immediately)
        │
        ▼
  run_evidently_drift        [DockerOperator / fraud-detection-pipeline:latest]
        │                    1. Resolves MLflow @champion + verifies snapshot MD5
        │                    2. Scores reference with champion -> fraud_probability
        │                    3. Filters live JSONL logs strictly to model_version == champion
        │                    4. Enforces >= 500 daily records & runs no-drift control check
        │                    5. Runs Evidently (KS, drift_share=0.30) + order_id concept drift
        │                    6. Uploads HTML + JSON + summary to s3://inference-logs/drift-reports/
        ▼
  evaluate_drift_result      [@task.branch]
       /        |         \
  <500/   drift |   clean  \
     ▼          ▼           ▼
record_      send_drift_   record_
insufficient _alert        healthy_day
_data        (CRITICAL/    (0 alerts)
(0 alerts)    WARNING)
```

### Alerting & Anti-False-Positive Guarantees
- **Drift Alert Condition:** Fires immediately whenever **`dataset_drift`** (significant KS shift across `>= 30%` of input features at `p < 0.05`) **OR** **`prediction_drift`** (significant shift in `fraud_probability` at `p < 0.05`) **OR** concept drift triggers.
- **Zero-Blind-Spot Pipeline Failure Alerts:** Every task has `on_retry_callback=alert_pipeline_retry` (immediate warning on attempt 1) and both task-level and DAG-level `on_failure_callback=alert_pipeline_failure` (immediate `CRITICAL` alert on MLflow/MinIO outage, MD5 mismatch, missing logs, container failure, or DAG timeout).
- **Multi-Channel Delivery (`alerting.py`):** Supports HTTP JSON webhooks (`DRIFT_ALERT_WEBHOOK_URL` — compatible with Slack, Mattermost, Discord, Alertmanager, ntfy), optional Telegram (`ALERT_TELEGRAM_BOT_TOKEN` + `ALERT_TELEGRAM_CHAT_ID`), and immutable local audit logging (`/pipeline-data/alerts/drift-alerts.jsonl`).
- **False-Positive Guardrails:** `DRIFT_SHARE = 0.30`, `MIN_DAILY_RECORDS = 500`, and an automated disjoint holdout control check (`--control-check`, empirically verified `0/5` false alarms across 5 random 500-row splits of `fraud_train.csv`).

---

## Serving API (FastAPI)

The `fraud-api` service (`src/fraud_detection/api.py`) exposes both low-latency inference and single-request pipeline execution with **4 Uvicorn workers**, **lifespan** management, and **SQLite WAL idempotency**:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (verifies loaded model SHA-256, feature count, SQLite store, and uptime) |
| `GET` | `/metrics` | Prometheus text exposition metrics (hidden from OpenAPI `/docs`) |
| `POST` | `/predict` | Single-transaction inference (optional `order_id`, `Idempotency-Key` replay & async JSONL logging) |
| `POST` | `/predict/batch` | Batch inference up to 1,000 rows (supports `order_id`, `Idempotency-Key` & async JSONL logging) |
| `POST` | `/pipeline/run` | Executes `validate -> preprocess -> train -> evaluate -> quality_gate -> predict` once per request (**requires `Idempotency-Key`**); atomically promotes & hot-reloads the model across all 4 workers if the gate passes |
| `GET` | `/pipeline/runs/{idempotency_key}` | Inspects stored status and results of a previous pipeline execution |

### Idempotency & Multi-Worker Guarantees
- Backed by a SQLite WAL database (`idempotency.py`) using atomic `BEGIN IMMEDIATE` reservations.
- Retrying with the same `Idempotency-Key` and identical payload returns the cached response immediately (`X-Idempotency-Replayed: true`) without re-running stages.
- Reusing an `Idempotency-Key` with a different payload or sending a concurrent duplicate while `in_progress` returns `409 Conflict`.
- On startup, FastAPI `lifespan` loads the model once per worker and recovers only stale (`>30m`) orphaned locks without disturbing active workers; on shutdown, it unloads the model and checkpoints the SQLite WAL cleanly.
- **Architectural Trade-off (Per-Pod SQLite in Kubernetes):** In the Kubernetes deployment (`k8s/deployment.yaml`), `/api-state/idempotency.db` is mounted on a per-pod `emptyDir` volume. This is an **intentional trade-off for operational simplicity** (avoiding an additional shared state dependency in the cluster and keeping pods self-contained under `readOnlyRootFilesystem: true`): idempotency guarantees hold **per pod** rather than globally across replicas or pod restarts. In a multi-replica production setup requiring strict cluster-wide deduplication, this store would be swapped for a shared backend (e.g., PostgreSQL or Redis).

---

## Fail-Fast CI & Tamper-Resistant Quality Gate

GitHub Actions (`.github/workflows/ci.yml`) is ordered strictly by the **Fail-Fast principle** across two sequential jobs on every `push` and `pull_request` to `main`:

1. **`checks` (Cheap Cloud Runner — `ubuntu-24.04`):**
   - **< 2s:** `poetry check --lock` -> `poetry run ruff check src tests` -> `poetry run ruff format --check src tests`
   - **~8s:** `poetry run pytest -q` (self-contained unit tests for data contract, API lifespan, idempotency, and quality-gate tamper protection)
2. **`quality-gate` (Cloud Runner — `ubuntu-24.04`, `needs: checks`):**
   - Wakes up **only after `checks` passes 100%**.
   - **~4s (Fail-Fast Data Checks, when DVC/MinIO remote secrets `MINIO_DVC_ENDPOINT`, `MINIO_DVC_USER`, `MINIO_DVC_PASSWORD` are set — or on a private `self-hosted` runner):** Verifies every DVC-tracked file in the commit exists in MinIO (`poetry run dvc status --cloud`), pulls snapshots (`poetry run dvc pull data/raw/fraud_train.csv data/raw/fraud_test.csv`), and enforces the shared `schema.py` contract (`poetry run model-validate data/raw/fraud_train.csv` and `fraud_test.csv --no-target`).
   - **Heavy Retraining (only when data is valid):** Runs `poetry run dvc repro --force` with the branch's code and config.
   - **Tamper-Resistant Quality Gate:** Extracts the trusted baseline `reports/metrics.json` directly from `origin/main` and runs `python -m fraud_detection.compare_metrics` enforcing fixed policy constants in `compare_metrics.py`:
     - `MAX_F1_DROP = 0.01`
     - `MIN_F1_FRAUD = 0.70`
     - `MIN_RECALL_FRAUD = 0.70`
   - Rejects any PR that attempts to inject `max_f1_drop`, `min_f1_fraud`, or `min_recall_fraud` into `configs/train.yaml`, ensuring gate thresholds cannot be bypassed via training config edits.

---

## Quick Start

### 1. Local Development & On-Demand Drift Monitoring
```bash
poetry install --extras monitor
poetry run ruff check src tests
poetry run ruff format --check src tests
poetry run pytest -q

# Start FastAPI with 4 workers (Swagger UI at http://127.0.0.1:8000/docs)
poetry run uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000 --workers 4

# Run champion-referenced Evidently drift check for a specific UTC day (outputs HTML + JSON)
export MLFLOW_TRACKING_URI=http://localhost:5001 MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false
export MINIO_ENDPOINT=http://localhost:9000
export AWS_ACCESS_KEY_ID="$MINIO_MONITOR_USER" AWS_SECRET_ACCESS_KEY="$MINIO_MONITOR_PASSWORD"
poetry run fraud-drift --day 2026-10-05 --control-check --output-dir reports/drift
```

### 2. Full Containerized Stack (MinIO + MLflow + Airflow 3 + FastAPI)
```bash
cp .env.example .env
# Fill in strong secrets in .env (and set DOCKER_GID)

# Build pipeline stage image used by Airflow DockerOperator
docker build -f Dockerfile.pipeline -t fraud-detection-pipeline:latest .

# Initialize Airflow metadata database once
docker compose up -d airflow-db
docker compose --profile init run --rm airflow-init

# Start all services
docker compose up -d --build
```

- **FastAPI Docs:** `http://127.0.0.1:8000/docs`
- **Airflow UI:** `http://127.0.0.1:8081`
- **MLflow UI:** `http://127.0.0.1:5001`
- **MinIO Console:** `http://127.0.0.1:9001`

### 3. Kubernetes Deployment (Minikube + External MLflow `@champion`)
```bash
# Ensure external MLflow + MinIO are running on the host
docker compose up -d minio postgres mlflow

# Build & load the API image into Minikube (and pin its immutable digest in k8s/)
docker build -f Dockerfile.api -t fraud-detection-api:latest .
minikube image load --overwrite fraud-detection-api:latest

# Enable metrics-server (required for HPA CPU metrics)
minikube addons enable metrics-server

# Apply Namespace + ExternalName services (mlflow, minio), Deployment, ClusterIP Service, HPA, and Drift CronJob
kubectl apply -f k8s/namespace-external.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
kubectl apply -f k8s/drift-monitor-cronjob.yaml

# Deploy Prometheus & Grafana monitoring stack
kubectl apply -k k8s/monitoring

# Verify rollout, HPA metrics, monitoring pods, and expose locally
kubectl rollout status deployment/fraud-api -n fraud-detection
kubectl get hpa -n fraud-detection
kubectl get pods -n monitoring
kubectl port-forward -n fraud-detection svc/fraud-api 8000:8000
kubectl port-forward -n monitoring svc/grafana 3000:3000
kubectl port-forward -n monitoring svc/prometheus 9090:9090
```

> `k8s/pod.yaml` is also provided for single-pod debugging. Every pod sets `MLFLOW_TRACKING_URI=http://mlflow:5001` and `MLFLOW_MODEL_URI=models:/fraud-detection@champion`, loading the registered `@champion` version directly from the host MLflow server and reporting `model_source`, `model_version`, and `mlflow_run_id` on `GET /ready`.

---

## Repository Structure

```text
fraud_detection/
├── .github/workflows/
│   ├── ci.yml                     # Lint, format, pytest, and model quality gate CI
│   └── cd.yml                     # SemVer release build, smoke test, Trivy scan & GHCR push
├── configs/train.yaml             # Data, preprocessing, model, and tracking config
├── dags/
│   ├── fraud_detection_pipeline.py  # Monthly Airflow 3 training & quality-gate DAG
│   └── drift_monitoring_dag.py      # Daily Airflow 3 Evidently drift DAG + immediate alerting
├── data/raw/*.dvc                   # DVC pointers for train/test datasets
├── k8s/
│   ├── namespace-external.yaml      # Namespace `fraud-detection` (restricted PSS) + ExternalName services
│   ├── pod.yaml                     # Single-container digest-pinned Pod manifest
│   ├── deployment.yaml              # Self-healing Deployment (probes, RollingUpdate, async logger, Prometheus annotations)
│   ├── service.yaml                 # ClusterIP Service (port 8000) across fraud-api replicas
│   ├── hpa.yaml                     # HorizontalPodAutoscaler (2–6 replicas, 60% CPU utilization target)
│   ├── drift-monitor-cronjob.yaml   # Hourly Kubernetes CronJob for drift monitoring (restricted PSS)
│   └── monitoring/                  # Kustomize Prometheus + Grafana stack & pre-provisioned dashboard
├── minio/
│   ├── api-logger-policy.json       # Least-privilege write-only policy for inference-logs/predictions/*
│   ├── drift-monitor-policy.json    # Read-only logs/landing + write-only drift-reports/* policy
│   └── ...                          # DVC, MLflow & pipeline MinIO IAM policies
├── reports/
│   ├── metrics.json                 # Tracked validation metrics (baseline for CI gate)
│   └── classification_report.txt    # Validation classification report
├── scripts/
│   └── load_test.py                 # Zero-dependency HTTP load test for HPA, burst & rolling updates
├── src/fraud_detection/
│   ├── schema.py                    # Single-source data contract (features, classes, RANGES)
│   ├── validate.py                  # Shared validator & `model-validate` CLI
│   ├── preprocessing.py             # Leak-free train_only IQR filtering & splits
│   ├── model.py                     # Scikit-learn pipeline factory
│   ├── train.py                     # DVC + MLflow training entrypoint (logs data_path & data_md5)
│   ├── pipeline.py                  # Modular stage CLI used by Airflow & FastAPI
│   ├── api.py                       # FastAPI app (lifespan, /metrics, /predict, /pipeline/run)
│   ├── metrics.py                   # Low-cardinality Prometheus Counter, Gauge & Histograms
│   ├── inference_logs.py            # Non-blocking queue + background batch JSONL uploader to MinIO
│   ├── drift.py                     # Champion-referenced Evidently AI data/prediction & concept drift CLI
│   ├── alerting.py                  # Multi-channel webhook / Telegram / JSONL immediate alerting
│   ├── idempotency.py               # Multi-worker SQLite WAL Idempotency-Key store
│   ├── schemas.py                   # Pydantic v2 schemas backed by schema.RANGES + order_id
│   └── compare_metrics.py           # Tamper-resistant CI metric comparison gate
├── tests/
│   ├── test_validate.py             # Data contract tests across CLI, Airflow, and FastAPI
│   ├── test_api.py                  # Lifespan, inference, pipeline & idempotency tests
│   ├── test_compare_metrics.py      # Quality gate & config tamper-protection tests
│   ├── test_inference_and_drift.py  # Async JSONL logger, MD5 verification, Evidently & concept drift tests
│   └── test_drift_dag_and_alerting.py # Airflow DAG structure, branching & live HTTP webhook alerting tests
├── Dockerfile.mlflow
├── Dockerfile.pipeline
├── Dockerfile.api
├── docker-compose.yaml
├── dvc.yaml / dvc.lock
└── pyproject.toml / poetry.lock
```
