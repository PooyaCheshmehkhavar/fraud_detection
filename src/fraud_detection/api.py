"""FastAPI serving & single-request idempotent pipeline service for fraud_detection.

Endpoints:
    GET  /health                          Liveness probe
    GET  /ready                           Readiness probe (model + idempotency store)
    GET  /metrics                         Prometheus scrape endpoint (text exposition format)
    POST /predict                         Single-transaction inference (idempotent when Idempotency-Key is sent)
    POST /predict/batch                   Batch transaction inference (idempotent when Idempotency-Key is sent)
    POST /pipeline/run                    Run validate -> preprocess -> train -> evaluate -> quality_gate -> predict
                                          once per request with strict Idempotency-Key enforcement
    GET  /pipeline/runs/{idempotency_key} Inspect stored status/result of a previous pipeline run
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from fraud_detection.idempotency import IdempotencyStore, compute_request_hash
from fraud_detection.inference_logs import InferenceLogger, record_of
from fraud_detection.metrics import (
    IN_FLIGHT,
    LATENCY,
    REQUESTS,
    effective_probability,
    observe_prediction_probability,
)
from fraud_detection.pipeline import (
    cmd_evaluate,
    cmd_predict,
    cmd_preprocess,
    cmd_train,
    cmd_validate,
)
from fraud_detection.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PipelineRunRequest,
    PipelineRunResponse,
    PredictionItem,
    PredictResponse,
    StageResult,
    TransactionFeatures,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("uvicorn.error")


def _resolve_project_path(raw: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (project_root / p).resolve()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_key(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw).strip("._-")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    prefix = cleaned[:40] if cleaned else "run"
    return f"{prefix}_{digest}"


class ModelRegistryState:
    """Thread-safe holder for the live scikit-learn Pipeline artifact."""

    def __init__(
        self,
        model_path: Path,
        mlflow_model_uri: str | None = None,
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.mlflow_model_uri = mlflow_model_uri.strip() if mlflow_model_uri else None
        self.mlflow_tracking_uri = mlflow_tracking_uri.strip() if mlflow_tracking_uri else None
        self._lock = threading.RLock()
        self.pipeline: Any = None
        self.feature_columns: list[str] = []
        self.model_type: str = "unknown"
        self.model_sha256: str = ""
        self.model_source: str = "local"
        self.model_version: str | None = None
        self.mlflow_run_id: str | None = None
        self._loaded_mtime_ns: int | None = None

    def _apply_artifact_file(self, artifact_path: Path) -> None:
        artifact = joblib.load(artifact_path)
        self.pipeline = artifact["pipeline"]
        self.feature_columns = list(artifact["feature_columns"])
        cfg = artifact.get("config") or {}
        self.model_type = str(cfg.get("model", {}).get("type", type(self.pipeline).__name__))
        self.model_sha256 = _file_sha256(artifact_path)

    def load(self) -> None:
        with self._lock:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
            stat_res = self.model_path.stat()
            self._apply_artifact_file(self.model_path)
            self.model_source = f"local:{self.model_path}"
            self.model_version = None
            self.mlflow_run_id = None
            self._loaded_mtime_ns = stat_res.st_mtime_ns

    def load_from_mlflow(self) -> None:
        """Resolve a registered MLflow model URI (e.g. models:/fraud-detection@champion) and load it."""
        if not self.mlflow_model_uri:
            raise ValueError("MLFLOW_MODEL_URI is not configured.")
        if not self.mlflow_model_uri.startswith("models:/"):
            raise ValueError(
                f"Unsupported MLFLOW_MODEL_URI={self.mlflow_model_uri!r}; expected 'models:/<name>@<alias>' or 'models:/<name>/<version>'."
            )

        import mlflow
        from mlflow.tracking import MlflowClient

        tracking_uri = self.mlflow_tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)

        spec = self.mlflow_model_uri[len("models:/") :]
        if "@" in spec:
            model_name, alias = spec.split("@", 1)
            mv = client.get_model_version_by_alias(model_name, alias)
        elif "/" in spec:
            model_name, version = spec.split("/", 1)
            mv = client.get_model_version(model_name, version)
        else:
            raise ValueError(
                f"Invalid MLFLOW_MODEL_URI={self.mlflow_model_uri!r}; specify '@<alias>' or '/<version>'."
            )

        with tempfile.TemporaryDirectory(prefix="mlflow_model_") as tmp_dir:
            downloaded_file: Path | None = None
            last_exc: Exception | None = None

            # Fast path: stream directly through the MLflow HTTP artifact proxy (avoids presigned
            # internal S3/MinIO hostnames that may not resolve from external clients or K8s pods).
            if (
                tracking_uri
                and tracking_uri.startswith(("http://", "https://"))
                and mv.source
                and mv.source.startswith("mlflow-artifacts:/")
            ):
                rel_path = mv.source[len("mlflow-artifacts:/") :].lstrip("/")
                if not rel_path.endswith(".joblib"):
                    rel_path = f"{rel_path.rstrip('/')}/model.joblib"
                proxy_url = (
                    f"{tracking_uri.rstrip('/')}/api/2.0/mlflow-artifacts/artifacts/{rel_path}"
                )
                try:
                    dest = Path(tmp_dir) / "model.joblib"
                    with urllib.request.urlopen(proxy_url, timeout=30) as resp:
                        dest.write_bytes(resp.read())
                    downloaded_file = dest
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc

            if downloaded_file is None:
                candidate_uris: list[str] = []
                if mv.run_id:
                    candidate_uris.append(f"runs:/{mv.run_id}/model/model.joblib")
                if mv.source:
                    candidate_uris.append(mv.source)
                for uri in candidate_uris:
                    try:
                        downloaded = Path(
                            mlflow.artifacts.download_artifacts(
                                artifact_uri=uri,
                                dst_path=tmp_dir,
                                tracking_uri=tracking_uri,
                            )
                        )
                        if downloaded.is_file():
                            downloaded_file = downloaded
                            break
                        nested = downloaded / "model.joblib"
                        if nested.is_file():
                            downloaded_file = nested
                            break
                    except Exception as exc:  # noqa: BLE001
                        last_exc = exc

            if downloaded_file is None:
                raise FileNotFoundError(
                    f"Could not download model.joblib for {self.mlflow_model_uri} "
                    f"(version={mv.version}, run_id={mv.run_id}): {last_exc}"
                )

            with self._lock:
                self._apply_artifact_file(downloaded_file)
                self.model_source = self.mlflow_model_uri
                self.model_version = str(mv.version)
                self.mlflow_run_id = mv.run_id
                self._loaded_mtime_ns = None

    def _reload_if_updated(self) -> None:
        """Keep all Uvicorn workers synchronized after another worker promotes model.joblib."""
        if self._loaded_mtime_ns is None or not self.model_path.is_file():
            return
        current_mtime_ns = self.model_path.stat().st_mtime_ns
        if self._loaded_mtime_ns != current_mtime_ns:
            self.load()

    def promote_from(self, candidate_model_path: Path) -> str:
        """Atomically replace models/model.joblib and hot-reload the live predictor."""
        with self._lock:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.model_path.with_suffix(".joblib.tmp")
            shutil.copy2(candidate_model_path, tmp_path)
            os.replace(tmp_path, self.model_path)
            self.load()
            return self.model_sha256

    def is_loaded(self) -> bool:
        with self._lock:
            return self.pipeline is not None and bool(self.feature_columns)

    def unload(self) -> None:
        """Release in-memory model references cleanly on shutdown."""
        with self._lock:
            self.pipeline = None
            self.feature_columns = []
            self.model_type = "unknown"
            self.model_sha256 = ""
            self.model_source = "local"
            self.model_version = None
            self.mlflow_run_id = None
            self._loaded_mtime_ns = None

    def predict_rows(self, rows: list[dict[str, float]]) -> tuple[list[PredictionItem], str, str]:
        with self._lock:
            self._reload_if_updated()
            if not self.is_loaded():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model is not loaded yet. Run POST /pipeline/run first or provide models/model.joblib.",
                )
            df = pd.DataFrame(rows)[self.feature_columns]
            preds = np.asarray(self.pipeline.predict(df), dtype=int)

            probs: np.ndarray | None = None
            if hasattr(self.pipeline, "predict_proba"):
                try:
                    probs = np.asarray(self.pipeline.predict_proba(df)[:, 1], dtype=float)
                except (AttributeError, NotImplementedError, ValueError):
                    probs = None

            scores: np.ndarray | None = None
            if hasattr(self.pipeline, "decision_function"):
                try:
                    scores = np.asarray(self.pipeline.decision_function(df), dtype=float)
                except (AttributeError, NotImplementedError, ValueError):
                    scores = None

            items: list[PredictionItem] = []
            for idx, pred in enumerate(preds):
                items.append(
                    PredictionItem(
                        prediction=int(pred),
                        is_fraud=bool(int(pred) == 1),
                        decision_score=round(float(scores[idx]), 6) if scores is not None else None,
                        probability=round(float(probs[idx]), 6) if probs is not None else None,
                    )
                )
            return items, self.model_type, self.model_sha256


def _prepare_cfg_for_root(config_path: Path, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Load YAML config and resolve data paths relative to project_root."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = dict(cfg.get("data") or {})
    if data_cfg.get("train_path"):
        data_cfg["train_path"] = str(_resolve_project_path(data_cfg["train_path"], project_root))
    if data_cfg.get("test_path"):
        data_cfg["test_path"] = str(_resolve_project_path(data_cfg["test_path"], project_root))
    cfg["data"] = data_cfg
    return cfg


def _execute_all_stages(
    req: PipelineRunRequest,
    idempotency_key: str,
    runs_dir: Path,
    model_state: ModelRegistryState,
    project_root: Path = PROJECT_ROOT,
) -> PipelineRunResponse:
    """Execute validate -> preprocess -> train -> evaluate -> quality_gate -> predict once."""
    config_path = _resolve_project_path(req.config_path, project_root)
    if not config_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Config file not found: {req.config_path}",
        )

    # Guard against path traversal outside project_root
    try:
        config_path.relative_to(project_root.resolve())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="config_path must stay inside the fraud_detection project directory.",
        ) from exc

    cfg = _prepare_cfg_for_root(config_path, project_root)
    run_key = _safe_key(idempotency_key)
    work_dir = (runs_dir / run_key).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    stages: list[StageResult] = []

    # Stage 1: validate
    t0 = time.perf_counter()
    cmd_validate(cfg, work_dir)
    val_report = json.loads((work_dir / "validation_report.json").read_text(encoding="utf-8"))
    stages.append(
        StageResult(
            stage="validate",
            status="completed",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=val_report,
        )
    )

    # Stage 2: preprocess
    t0 = time.perf_counter()
    cmd_preprocess(cfg, work_dir)
    prep_meta = json.loads((work_dir / "preprocess_meta.json").read_text(encoding="utf-8"))
    stages.append(
        StageResult(
            stage="preprocess",
            status="completed",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=prep_meta["stats"],
        )
    )

    # Stage 3: train
    t0 = time.perf_counter()
    cmd_train(cfg, work_dir)
    stages.append(
        StageResult(
            stage="train",
            status="completed",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary={
                "model_type": cfg.get("model", {}).get("type", "svc"),
                "model_artifact": str(work_dir / "model.joblib"),
            },
        )
    )

    # Stage 4: evaluate (+ optional MLflow logging if MLFLOW_TRACKING_URI is set)
    t0 = time.perf_counter()
    run_name = req.run_name or f"api-{run_key}"
    cmd_evaluate(cfg, work_dir, config_path, run_name=run_name)
    eval_payload = json.loads((work_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics = eval_payload["metrics"]
    mlflow_run_id = eval_payload.get("mlflow_run_id")
    stages.append(
        StageResult(
            stage="evaluate",
            status="completed",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary={"metrics": metrics, "mlflow_run_id": mlflow_run_id},
        )
    )

    # Stage 5: quality_gate
    t0 = time.perf_counter()
    recall = float(metrics.get("recall_fraud", 0.0))
    f1 = float(metrics.get("f1_fraud", 0.0))
    gate_passed = recall >= req.min_recall_fraud and f1 >= req.min_f1_fraud
    stages.append(
        StageResult(
            stage="quality_gate",
            status="completed",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary={
                "passed": gate_passed,
                "recall_fraud": recall,
                "min_recall_fraud": req.min_recall_fraud,
                "f1_fraud": f1,
                "min_f1_fraud": req.min_f1_fraud,
            },
        )
    )

    # Stage 6: predict (only if quality gate passes)
    prediction_summary: dict[str, Any] | None = None
    promoted = False
    model_sha256: str | None = None

    if gate_passed:
        t0 = time.perf_counter()
        cmd_predict(cfg, work_dir)
        prediction_summary = json.loads(
            (work_dir / "prediction_summary.json").read_text(encoding="utf-8")
        )
        stages.append(
            StageResult(
                stage="predict",
                status="completed",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                summary=prediction_summary,
            )
        )
        if req.promote_to_live_model:
            model_sha256 = model_state.promote_from(work_dir / "model.joblib")
            promoted = True
        else:
            model_sha256 = _file_sha256(work_dir / "model.joblib")
    else:
        stages.append(
            StageResult(
                stage="predict",
                status="skipped",
                duration_ms=0.0,
                summary={"reason": "quality_gate_failed"},
            )
        )

    return PipelineRunResponse(
        run_key=run_key,
        idempotency_key=idempotency_key,
        replayed=False,
        work_dir=str(work_dir),
        quality_gate_passed=gate_passed,
        promoted=promoted,
        stages=stages,
        metrics=metrics,
        mlflow_run_id=mlflow_run_id,
        prediction_summary=prediction_summary,
        model_sha256=model_sha256,
    )


def create_app(
    model_path: Path | None = None,
    idempotency_db_path: Path | None = None,
    runs_dir: Path | None = None,
    project_root: Path | None = None,
    mlflow_model_uri: str | None = None,
    mlflow_tracking_uri: str | None = None,
    inference_logger: InferenceLogger | None = None,
) -> FastAPI:
    root = (project_root or PROJECT_ROOT).resolve()
    resolved_model_path = _resolve_project_path(
        model_path or os.getenv("FRAUD_MODEL_PATH", "models/model.joblib"),
        root,
    )
    resolved_db_path = _resolve_project_path(
        idempotency_db_path or os.getenv("FRAUD_IDEMPOTENCY_DB", "reports/api_idempotency.db"),
        root,
    )
    resolved_runs_dir = _resolve_project_path(
        runs_dir or os.getenv("FRAUD_RUNS_DIR", "reports/api_runs"),
        root,
    )
    resolved_mlflow_model_uri = (
        mlflow_model_uri if mlflow_model_uri is not None else os.getenv("MLFLOW_MODEL_URI")
    )
    resolved_mlflow_tracking_uri = (
        mlflow_tracking_uri if mlflow_tracking_uri is not None else os.getenv("MLFLOW_TRACKING_URI")
    )

    model_state = ModelRegistryState(
        resolved_model_path,
        mlflow_model_uri=resolved_mlflow_model_uri,
        mlflow_tracking_uri=resolved_mlflow_tracking_uri,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        # --- Startup ---
        resolved_runs_dir.mkdir(parents=True, exist_ok=True)
        store = IdempotencyStore(resolved_db_path)
        recovered = store.recover_stale_in_progress()
        if recovered:
            logger.warning(
                "Recovered %d stale in_progress idempotency lock(s) on startup.", recovered
            )

        if model_state.mlflow_model_uri:
            try:
                model_state.load_from_mlflow()
                logger.info(
                    "Loaded model from MLflow: uri=%s version=%s run_id=%s type=%s features=%d sha256=%s tracking_uri=%s",
                    model_state.model_source,
                    model_state.model_version,
                    model_state.mlflow_run_id,
                    model_state.model_type,
                    len(model_state.feature_columns),
                    model_state.model_sha256[:12],
                    model_state.mlflow_tracking_uri,
                )
            except Exception:
                logger.exception(
                    "Failed to load model from MLflow uri=%s (tracking_uri=%s); /ready will answer 503.",
                    model_state.mlflow_model_uri,
                    model_state.mlflow_tracking_uri,
                )
        elif model_state.model_path.is_file():
            model_state.load()
            logger.info(
                "Loaded local model on startup: path=%s type=%s features=%d sha256=%s",
                model_state.model_path,
                model_state.model_type,
                len(model_state.feature_columns),
                model_state.model_sha256[:12],
            )
        else:
            logger.warning("No model artifact found at %s on startup.", model_state.model_path)

        resolved_inf_logger = (
            inference_logger if inference_logger is not None else InferenceLogger.from_env()
        )
        if resolved_inf_logger is not None:
            resolved_inf_logger.start()

        app_instance.state.model_state = model_state
        app_instance.state.idem_store = store
        app_instance.state.runs_dir = resolved_runs_dir
        app_instance.state.started_at = time.monotonic()
        app_instance.state.inference_logger = resolved_inf_logger

        try:
            yield
        finally:
            # --- Shutdown ---
            logger.info(
                "Shutting down Fraud Detection API: flushing inference logs, unloading model and checkpointing SQLite WAL."
            )
            if resolved_inf_logger is not None:
                resolved_inf_logger.stop()
            model_state.unload()
            store.close()

    app = FastAPI(
        title="Fraud Detection MLOps Service",
        version="1.0.0",
        description=(
            "FastAPI service for fraud_detection: real-time/batch inference plus "
            "single-request full pipeline execution (validate -> preprocess -> train -> "
            "evaluate -> quality_gate -> predict) with persistent SQLite Idempotency-Key enforcement."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def record_metrics(request: Request, call_next: Any) -> Response:
        """Count and time every request under its route template, failures included."""
        started = time.perf_counter()
        status_code = 500  # stays 500 when the endpoint raises instead of answering
        try:
            with IN_FLIGHT.track_inprogress():
                response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            endpoint = route.path if route else "unmatched"
            LATENCY.labels(endpoint).observe(time.perf_counter() - started)
            REQUESTS.labels(endpoint, request.method, str(status_code)).inc()

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        """The current value of every metric, in the text format Prometheus scrapes."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    def _get_idem_store() -> IdempotencyStore:
        store = getattr(app.state, "idem_store", None)
        if store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service lifespan has not initialized the idempotency store yet.",
            )
        return store

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready() -> dict[str, Any]:
        store = _get_idem_store()
        db_ok = store.ping()
        loaded = model_state.is_loaded()
        if not db_ok or not loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"idempotency_store_ok": db_ok, "model_loaded": loaded},
            )
        started_at = getattr(app.state, "started_at", None)
        return {
            "status": "ready",
            "model_source": model_state.model_source,
            "model_version": model_state.model_version,
            "mlflow_run_id": model_state.mlflow_run_id,
            "model_type": model_state.model_type,
            "model_sha256": model_state.model_sha256,
            "num_features": len(model_state.feature_columns),
            "idempotency_store": "ok",
            "uptime_seconds": round(time.monotonic() - started_at, 2)
            if started_at is not None
            else 0.0,
        }

    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict_one(
        payload: TransactionFeatures,
        response: Response,
        idempotency_key: str | None = Header(
            default=None, alias="Idempotency-Key", min_length=1, max_length=128
        ),
    ) -> PredictResponse:
        store = _get_idem_store()
        endpoint = "POST /predict"
        body_dict = payload.model_dump()

        if idempotency_key is not None:
            req_hash = compute_request_hash(endpoint, body_dict)
            decision = store.begin(idempotency_key, endpoint, req_hash)
            if decision.action == "conflict":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=decision.detail)
            if decision.action == "in_progress":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=decision.detail)
            if decision.action == "replay" and decision.response_body is not None:
                response.headers["X-Idempotency-Replayed"] = "true"
                replayed_body = dict(decision.response_body)
                replayed_body["replayed"] = True
                return PredictResponse(**replayed_body)

        try:
            items, model_type, model_sha256 = model_state.predict_rows([body_dict])
            resolved_order_id = payload.order_id or str(uuid.uuid4())
            item = items[0].model_copy(update={"order_id": resolved_order_id})
            observe_prediction_probability(
                model_state.model_version,
                item.probability,
                item.decision_score,
            )
            inf_logger: InferenceLogger | None = getattr(app.state, "inference_logger", None)
            if inf_logger is not None:
                prob = effective_probability(item.probability, item.decision_score)
                inf_logger.write(
                    record_of(
                        order=body_dict,
                        order_id=resolved_order_id,
                        probability=prob if prob is not None else float(item.prediction),
                        is_fraud=item.is_fraud,
                        prediction=item.prediction,
                        decision_score=item.decision_score,
                        version=model_state.model_version or "local",
                    )
                )
            result = PredictResponse(
                **item.model_dump(),
                model_type=model_type,
                model_sha256=model_sha256,
                idempotency_key=idempotency_key,
                replayed=False,
            )
            if idempotency_key is not None:
                store.complete(idempotency_key, status.HTTP_200_OK, result.model_dump())
                response.headers["X-Idempotency-Replayed"] = "false"
            return result
        except Exception:
            if idempotency_key is not None:
                store.abort(idempotency_key)
            raise

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    def predict_batch(
        payload: BatchPredictRequest,
        response: Response,
        idempotency_key: str | None = Header(
            default=None, alias="Idempotency-Key", min_length=1, max_length=128
        ),
    ) -> BatchPredictResponse:
        store = _get_idem_store()
        endpoint = "POST /predict/batch"
        body_dict = payload.model_dump()

        if idempotency_key is not None:
            req_hash = compute_request_hash(endpoint, body_dict)
            decision = store.begin(idempotency_key, endpoint, req_hash)
            if decision.action == "conflict":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=decision.detail)
            if decision.action == "in_progress":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=decision.detail)
            if decision.action == "replay" and decision.response_body is not None:
                response.headers["X-Idempotency-Replayed"] = "true"
                replayed_body = dict(decision.response_body)
                replayed_body["replayed"] = True
                return BatchPredictResponse(**replayed_body)

        try:
            rows = [t.model_dump() for t in payload.transactions]
            items, model_type, model_sha256 = model_state.predict_rows(rows)
            inf_logger: InferenceLogger | None = getattr(app.state, "inference_logger", None)
            version_label = model_state.model_version or "local"
            enriched_items: list[PredictionItem] = []
            for row, item in zip(rows, items, strict=True):
                resolved_order_id = row.get("order_id") or str(uuid.uuid4())
                enriched = item.model_copy(update={"order_id": resolved_order_id})
                enriched_items.append(enriched)
                observe_prediction_probability(
                    model_state.model_version,
                    enriched.probability,
                    enriched.decision_score,
                )
                if inf_logger is not None:
                    prob = effective_probability(enriched.probability, enriched.decision_score)
                    inf_logger.write(
                        record_of(
                            order=row,
                            order_id=resolved_order_id,
                            probability=prob if prob is not None else float(enriched.prediction),
                            is_fraud=enriched.is_fraud,
                            prediction=enriched.prediction,
                            decision_score=enriched.decision_score,
                            version=version_label,
                        )
                    )
            result = BatchPredictResponse(
                count=len(enriched_items),
                fraud_count=sum(1 for item in enriched_items if item.is_fraud),
                predictions=enriched_items,
                model_type=model_type,
                model_sha256=model_sha256,
                idempotency_key=idempotency_key,
                replayed=False,
            )
            if idempotency_key is not None:
                store.complete(idempotency_key, status.HTTP_200_OK, result.model_dump())
                response.headers["X-Idempotency-Replayed"] = "false"
            return result
        except Exception:
            if idempotency_key is not None:
                store.abort(idempotency_key)
            raise

    @app.post("/pipeline/run", response_model=PipelineRunResponse, tags=["pipeline"])
    def run_pipeline(
        payload: PipelineRunRequest,
        response: Response,
        idempotency_key: str = Header(
            ...,
            alias="Idempotency-Key",
            min_length=1,
            max_length=128,
            description="Unique key per logical pipeline execution to guarantee strict idempotency.",
        ),
    ) -> PipelineRunResponse:
        store = _get_idem_store()
        endpoint = "POST /pipeline/run"
        body_dict = payload.model_dump()
        req_hash = compute_request_hash(endpoint, body_dict)

        decision = store.begin(idempotency_key, endpoint, req_hash)
        if decision.action == "conflict":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=decision.detail)
        if decision.action == "in_progress":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=decision.detail)
        if decision.action == "replay" and decision.response_body is not None:
            response.headers["X-Idempotency-Replayed"] = "true"
            replayed_body = dict(decision.response_body)
            replayed_body["replayed"] = True
            return PipelineRunResponse(**replayed_body)

        try:
            result = _execute_all_stages(
                req=payload,
                idempotency_key=idempotency_key,
                runs_dir=resolved_runs_dir,
                model_state=model_state,
                project_root=root,
            )
            store.complete(idempotency_key, status.HTTP_200_OK, result.model_dump())
            response.headers["X-Idempotency-Replayed"] = "false"
            return result
        except Exception:
            store.abort(idempotency_key)
            raise

    @app.get("/pipeline/runs/{idempotency_key}", tags=["pipeline"])
    def get_pipeline_run(idempotency_key: str) -> dict[str, Any]:
        store = _get_idem_store()
        record = store.get(idempotency_key)
        if record is None or record["endpoint"] != "POST /pipeline/run":
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No pipeline run found for Idempotency-Key={idempotency_key!r}.",
            )
        return record

    return app


app = create_app()
