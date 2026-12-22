"""Data-contract validator and `model-validate` CLI built on schema.py.

Usage:
    poetry run model-validate data/raw/fraud_train.csv
    poetry run model-validate data/raw/fraud_test.csv --no-target
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.schema import (
    ALLOWED_CLASSES,
    FEATURE_COLUMNS,
    RANGES,
    TARGET_COLUMN,
)


def validate_dataframe(
    df: pd.DataFrame,
    *,
    require_target: bool = True,
    target_column: str = TARGET_COLUMN,
) -> list[str]:
    """Return every data-contract violation found in `df` (empty list means valid)."""
    if df.empty:
        return ["dataset is empty (0 rows)"]

    expected_cols = [*FEATURE_COLUMNS, target_column] if require_target else list(FEATURE_COLUMNS)
    missing = [col for col in expected_cols if col not in df.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]

    violations: list[str] = []

    for col in expected_cols:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            violations.append(f"{col} has {null_count} null values")

    if violations:
        return violations

    for col in FEATURE_COLUMNS:
        series = pd.to_numeric(df[col], errors="coerce")
        bad_type = int(series.isna().sum())
        if bad_type > 0:
            violations.append(f"{col} has {bad_type} non-numeric values")
            continue

        arr = series.to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            violations.append(f"{col} contains infinite values")
            continue

        low, high = RANGES[col]
        actual_min = float(arr.min())
        actual_max = float(arr.max())
        if actual_min < low or actual_max > high:
            violations.append(
                f"{col} outside [{low}, {high}]: min={actual_min:.4f}, max={actual_max:.4f}"
            )

    if require_target:
        target_num = pd.to_numeric(df[target_column], errors="coerce")
        if target_num.isna().any():
            violations.append(f"{target_column} has non-numeric values")
        else:
            unique_vals = set(target_num.unique().tolist())
            invalid = sorted(v for v in unique_vals if v not in ALLOWED_CLASSES)
            if invalid:
                violations.append(
                    f"{target_column} has invalid class values: {invalid} "
                    f"(allowed: {sorted(ALLOWED_CLASSES)})"
                )
            elif {int(v) for v in unique_vals} != set(ALLOWED_CLASSES):
                violations.append(
                    f"{target_column} must contain both classes {sorted(ALLOWED_CLASSES)}, "
                    f"found {sorted(int(v) for v in unique_vals)}"
                )

    return violations


def validate_csv(
    csv_path: Path,
    *,
    require_target: bool = True,
    target_column: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Load `csv_path`, validate it against schema.py, and return a summary report."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    violations = validate_dataframe(
        df,
        require_target=require_target,
        target_column=target_column,
    )
    if violations:
        raise ValueError(f"{csv_path.name} breaks the data contract: {'; '.join(violations)}")

    report: dict[str, Any] = {
        "status": "valid",
        "path": str(csv_path),
        "rows": len(df),
        "num_features": len(FEATURE_COLUMNS),
        "null_cells": int(df.isna().sum().sum()),
    }
    if require_target:
        report["fraud_count"] = int((df[target_column] == 1).sum())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a fraud_detection CSV snapshot against the shared schema.py contract."
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to CSV snapshot (e.g. data/raw/fraud_train.csv).",
    )
    parser.add_argument(
        "--no-target",
        action="store_true",
        help="Validate a feature-only inference/test snapshot without the Class column.",
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default=TARGET_COLUMN,
        help=f"Target column name (default: {TARGET_COLUMN}).",
    )
    args = parser.parse_args(argv)

    try:
        report = validate_csv(
            args.csv_path,
            require_target=not args.no_target,
            target_column=args.target_column,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[model-validate] FAILED: {exc}", file=sys.stderr)
        return 1

    print(f"[model-validate] OK -> {json.dumps(report)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
