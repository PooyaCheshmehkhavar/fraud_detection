"""Low-cardinality Prometheus metrics for the Fraud Detection FastAPI service.

Cardinality rules enforced here:
- ``endpoint`` always uses the FastAPI route template (e.g. ``/pipeline/runs/{idempotency_key}``)
  or ``"unmatched"`` for 404s, never the raw URL path.
- ``model_version`` uses the bounded MLflow version string or ``"local"`` — never high-cardinality
  identifiers such as ``model_sha256``, ``mlflow_run_id``, or ``Idempotency-Key``.
- ``IN_FLIGHT`` carries no labels at all.
"""

from __future__ import annotations

import math

from prometheus_client import Counter, Gauge, Histogram

# 0.1 s is the p95 target of /predict. With it as a bucket boundary, the exact share
# of requests that met the target is read straight from the le="0.1" bucket.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
PROBABILITY_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

REQUESTS = Counter(
    "fraud_api_requests_total",
    "HTTP requests answered, by route template, method and status code.",
    ["endpoint", "method", "status"],
)
LATENCY = Histogram(
    "fraud_api_request_duration_seconds",
    "Time from a request's arrival to its response, in seconds.",
    ["endpoint"],
    buckets=LATENCY_BUCKETS,
)
IN_FLIGHT = Gauge(
    "fraud_api_requests_in_flight",
    "HTTP requests being processed right now.",
)
PREDICTION_PROBABILITY = Histogram(
    "fraud_api_prediction_probability",
    "Predicted fraud probability of every scored transaction, by model version.",
    ["model_version"],
    buckets=PROBABILITY_BUCKETS,
)
INFERENCE_RECORDS = Counter(
    "fraud_api_inference_records_total",
    "Inference log records by delivery outcome (uploaded, dropped, failed).",
    ["status"],
)


def effective_probability(
    probability: float | None,
    decision_score: float | None = None,
) -> float | None:
    """Return bounded [0, 1] fraud probability, falling back to sigmoid(decision_score)."""
    value: float | None = probability
    if value is None and decision_score is not None:
        clamped = max(-500.0, min(500.0, float(decision_score)))
        value = 1.0 / (1.0 + math.exp(-clamped))
    if value is None:
        return None
    return max(0.0, min(1.0, float(value)))


def observe_prediction_probability(
    model_version: str | None,
    probability: float | None,
    decision_score: float | None = None,
) -> None:
    """Record a scored transaction's probability under a bounded model_version label.

    Models without ``predict_proba`` (such as linear SVC) expose a ``decision_score``;
    we map it through a numerically stable logistic sigmoid into [0, 1] so the
    distribution remains observable across all model families.
    """
    bounded = effective_probability(probability, decision_score)
    if bounded is None:
        return

    version_label = model_version or "local"
    PREDICTION_PROBABILITY.labels(version_label).observe(bounded)
