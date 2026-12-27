"""Pydantic schemas for the Fraud Detection FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.schema import RANGES


def _bounded(col: str) -> Any:
    low, high = RANGES[col]
    return Field(..., ge=low, le=high, allow_inf_nan=False)


class TransactionFeatures(BaseModel):
    """30 credit-card transaction features constrained by the shared schema.py contract."""

    model_config = ConfigDict(extra="forbid")

    order_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional business order/transaction identifier for delayed outcome joins.",
    )
    Time: float = _bounded("Time")
    V1: float = _bounded("V1")
    V2: float = _bounded("V2")
    V3: float = _bounded("V3")
    V4: float = _bounded("V4")
    V5: float = _bounded("V5")
    V6: float = _bounded("V6")
    V7: float = _bounded("V7")
    V8: float = _bounded("V8")
    V9: float = _bounded("V9")
    V10: float = _bounded("V10")
    V11: float = _bounded("V11")
    V12: float = _bounded("V12")
    V13: float = _bounded("V13")
    V14: float = _bounded("V14")
    V15: float = _bounded("V15")
    V16: float = _bounded("V16")
    V17: float = _bounded("V17")
    V18: float = _bounded("V18")
    V19: float = _bounded("V19")
    V20: float = _bounded("V20")
    V21: float = _bounded("V21")
    V22: float = _bounded("V22")
    V23: float = _bounded("V23")
    V24: float = _bounded("V24")
    V25: float = _bounded("V25")
    V26: float = _bounded("V26")
    V27: float = _bounded("V27")
    V28: float = _bounded("V28")
    Amount: float = _bounded("Amount")


class PredictionItem(BaseModel):
    order_id: str | None = None
    prediction: int
    is_fraud: bool
    decision_score: float | None = None
    probability: float | None = None


class PredictResponse(PredictionItem):
    model_type: str
    model_sha256: str
    idempotency_key: str | None = None
    replayed: bool = False


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictResponse(BaseModel):
    count: int
    fraud_count: int
    predictions: list[PredictionItem]
    model_type: str
    model_sha256: str
    idempotency_key: str | None = None
    replayed: bool = False


class PipelineRunRequest(BaseModel):
    """Parameters for executing all fraud_detection pipeline stages in one request."""

    model_config = ConfigDict(extra="forbid")

    config_path: str = Field(
        default="configs/train.yaml",
        description="Relative path (under fraud_detection/) to the YAML config.",
    )
    run_name: str | None = Field(
        default=None,
        description="Optional MLflow run name override (defaults to api-<run_key>).",
    )
    min_recall_fraud: float = Field(default=0.70, ge=0.0, le=1.0)
    min_f1_fraud: float = Field(default=0.70, ge=0.0, le=1.0)
    promote_to_live_model: bool = Field(
        default=True,
        description="If true and quality gate passes, promote model.joblib and hot-reload live predictor.",
    )


class StageResult(BaseModel):
    stage: str
    status: Literal["completed", "skipped"]
    duration_ms: float
    summary: dict[str, Any] = Field(default_factory=dict)


class PipelineRunResponse(BaseModel):
    run_key: str
    idempotency_key: str
    replayed: bool = False
    work_dir: str
    quality_gate_passed: bool
    promoted: bool
    stages: list[StageResult]
    metrics: dict[str, float]
    mlflow_run_id: str | None = None
    prediction_summary: dict[str, Any] | None = None
    model_sha256: str | None = None
