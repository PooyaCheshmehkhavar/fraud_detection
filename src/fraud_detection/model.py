"""Model factory for fraud detection experiments."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(model_cfg: dict[str, Any], scaling_enabled: bool = False) -> Pipeline:
    """Create a scikit-learn Pipeline from YAML model configuration."""
    model_type = str(model_cfg.get("type", "svc")).lower()
    params = dict(model_cfg.get("params") or {})

    if model_type == "svc":
        estimator = SVC(**params)
    elif model_type == "logistic_regression":
        estimator = LogisticRegression(**params)
    elif model_type == "random_forest":
        estimator = RandomForestClassifier(**params)
    else:
        raise ValueError(
            f"Unsupported model.type={model_type!r}. Choose from 'svc', 'logistic_regression', 'random_forest'."
        )

    steps: list[tuple[str, Any]] = []
    if scaling_enabled:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)
