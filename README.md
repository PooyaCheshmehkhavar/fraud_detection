# Credit Card Fraud Detection — From Notebook to Production (MLOps)

An end-to-end MLOps engineering repository that takes a credit-card fraud detection model from an exploratory Jupyter notebook to a reproducible, automated, containerized, and CI-gated production system.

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
8. **Kubernetes Deployment on Minikube (`k8s/`)** (`namespace-external.yaml`, `pod.yaml`, `deployment.yaml`, `service.yaml`, `hpa.yaml`)
   - Isolated `fraud-detection` namespace enforced with Pod Security Admission (`pod-security.kubernetes.io/enforce: restricted`, `warn: restricted`) and `ExternalName` DNS aliases (`mlflow`, `minio` → `host.minikube.internal`) so external MLflow/MinIO services stay outside the cluster.
   - Digest-pinned non-root (`USER 10001`, SUID-free) `fraud-api` workloads (`WEB_CONCURRENCY=1`, `200m/256Mi` requests, `500m/512Mi` limits) with Pod/Container `securityContext` (`runAsNonRoot`, `seccompProfile: RuntimeDefault`, `allowPrivilegeEscalation: false`, `drop: ["ALL"]`, `readOnlyRootFilesystem: true`), `imagePullSecrets` (`ghcr-pull-secret`), zero-downtime `RollingUpdate` (`maxSurge: 2`, `maxUnavailable: 0`, `minReadySeconds: 5`), coordinated probes, `preStop` graceful-drain hook, `ClusterIP` `Service`, and CPU-based `HorizontalPodAutoscaler` (`2–6` replicas at `60%` target CPU utilization).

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

## Serving API (FastAPI)

The `fraud-api` service (`src/fraud_detection/api.py`) exposes both low-latency inference and single-request pipeline execution with **4 Uvicorn workers**, **lifespan** management, and **SQLite WAL idempotency**:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (verifies loaded model SHA-256, feature count, SQLite store, and uptime) |
| `POST` | `/predict` | Single-transaction inference (supports `Idempotency-Key` replay & `409 Conflict` detection) |
| `POST` | `/predict/batch` | Batch inference up to 1,000 rows (supports `Idempotency-Key`) |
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

### 1. Local Development
```bash
poetry install
poetry run ruff check src tests
poetry run ruff format --check src tests
poetry run pytest -q

# Start FastAPI with 4 workers (Swagger UI at http://127.0.0.1:8000/docs)
poetry run uvicorn fraud_detection.api:app --host 127.0.0.1 --port 8000 --workers 4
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

# Apply Namespace + ExternalName services (mlflow, minio), Deployment, ClusterIP Service, and HPA (2–6 replicas @ 60% CPU)
kubectl apply -f k8s/namespace-external.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml

# Verify rollout, HPA metrics, MLflow @champion startup logs, and expose locally
kubectl rollout status deployment/fraud-api -n fraud-detection
kubectl get hpa -n fraud-detection
kubectl logs -n fraud-detection -l app=fraud-api --tail=20
kubectl port-forward -n fraud-detection svc/fraud-api 8000:8000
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
├── dags/fraud_detection_pipeline.py  # Airflow 3 DAG (DockerOperator + MLflow + quality gate)
├── data/raw/*.dvc                 # DVC pointers for train/test datasets
├── k8s/
│   ├── namespace-external.yaml    # Namespace `fraud-detection` + ExternalName services (mlflow, minio)
│   ├── pod.yaml                   # Single-container digest-pinned Pod manifest
│   ├── deployment.yaml            # Self-healing Deployment (WEB_CONCURRENCY=1, probes, RollingUpdate)
│   ├── service.yaml               # ClusterIP Service (port 8000) across fraud-api replicas
│   └── hpa.yaml                   # HorizontalPodAutoscaler (2–6 replicas, 60% CPU utilization target)
├── minio/                         # Least-privilege MinIO IAM policy definitions
├── reports/
│   ├── metrics.json               # Tracked validation metrics (baseline for CI gate)
│   └── classification_report.txt  # Validation classification report
├── scripts/
│   └── load_test.py               # Zero-dependency HTTP load test for HPA & rolling updates
├── src/fraud_detection/
│   ├── schema.py                  # Single-source data contract (features, classes, RANGES)
│   ├── validate.py                # Shared validator & `model-validate` CLI
│   ├── preprocessing.py           # Leak-free train_only IQR filtering & splits
│   ├── model.py                   # Scikit-learn pipeline factory
│   ├── train.py                   # DVC + MLflow training entrypoint
│   ├── pipeline.py                # Modular stage CLI used by Airflow & FastAPI
│   ├── api.py                     # FastAPI app (lifespan, inference, /pipeline/run)
│   ├── idempotency.py             # Multi-worker SQLite WAL Idempotency-Key store
│   ├── schemas.py                 # Pydantic v2 schemas backed by schema.RANGES
│   └── compare_metrics.py         # Tamper-resistant CI metric comparison gate
├── tests/
│   ├── test_validate.py           # Data contract tests across CLI, Airflow, and FastAPI
│   ├── test_api.py                # Lifespan, inference, pipeline & idempotency tests
│   └── test_compare_metrics.py    # Quality gate & config tamper-protection tests
├── Dockerfile.mlflow
├── Dockerfile.pipeline
├── Dockerfile.api
├── docker-compose.yaml
├── dvc.yaml / dvc.lock
└── pyproject.toml / poetry.lock
```
