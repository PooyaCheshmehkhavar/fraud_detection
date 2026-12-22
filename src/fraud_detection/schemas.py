"""Pydantic schemas for the Fraud Detection FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TransactionFeatures(BaseModel):
    """30 credit-card transaction features matching fraud_train.csv / fraud_test.csv."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., allow_inf_nan=False)
    V1: float = Field(..., allow_inf_nan=False)
    V2: float = Field(..., allow_inf_nan=False)
    V3: float = Field(..., allow_inf_nan=False)
    V4: float = Field(..., allow_inf_nan=False)
    V5: float = Field(..., allow_inf_nan=False)
    V6: float = Field(..., allow_inf_nan=False)
    V7: float = Field(..., allow_inf_nan=False)
    V8: float = Field(..., allow_inf_nan=False)
    V9: float = Field(..., allow_inf_nan=False)
    V10: float = Field(..., allow_inf_nan=False)
    V11: float = Field(..., allow_inf_nan=False)
    V12: float = Field(..., allow_inf_nan=False)
    V13: float = Field(..., allow_inf_nan=False)
    V14: float = Field(..., allow_inf_nan=False)
    V15: float = Field(..., allow_inf_nan=False)
    V16: float = Field(..., allow_inf_nan=False)
    V17: float = Field(..., allow_inf_nan=False)
    V18: float = Field(..., allow_inf_nan=False)
    V19: float = Field(..., allow_inf_nan=False)
    V20: float = Field(..., allow_inf_nan=False)
    V21: float = Field(..., allow_inf_nan=False)
    V22: float = Field(..., allow_inf_nan=False)
    V23: float = Field(..., allow_inf_nan=False)
    V24: float = Field(..., allow_inf_nan=False)
    V25: float = Field(..., allow_inf_nan=False)
    V26: float = Field(..., allow_inf_nan=False)
    V27: float = Field(..., allow_inf_nan=False)
    V28: float = Field(..., allow_inf_nan=False)
    Amount: float = Field(..., ge=0.0, allow_inf_nan=False)


class PredictionItem(BaseModel):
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
