"""Single source of truth for the fraud_detection data contract.

One contract, three checkpoints:
    1. FastAPI serving  (schemas.py -> TransactionFeatures)
    2. CI model job     (validate.py -> `poetry run model-validate`)
    3. Airflow pipeline (pipeline.py -> `cmd_validate`)
"""

from __future__ import annotations

TARGET_COLUMN: str = "Class"
ALLOWED_CLASSES: frozenset[int] = frozenset({0, 1})

PCA_FEATURES: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
FEATURE_COLUMNS: tuple[str, ...] = ("Time", *PCA_FEATURES, "Amount")
TRAIN_COLUMNS: tuple[str, ...] = (*FEATURE_COLUMNS, TARGET_COLUMN)

# Valid numeric bounds (min, max) for every feature in the contract.
# Tight enough to catch unit-mismatch or corrupted exports while covering
# legitimate credit-card transaction distributions.
RANGES: dict[str, tuple[float, float]] = {
    "Time": (0.0, 200_000.0),
    **{col: (-100.0, 100.0) for col in PCA_FEATURES},
    "Amount": (0.0, 50_000.0),
}
