"""Tests for the shared schema.py data contract across CLI, Airflow, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from fraud_detection.schema import FEATURE_COLUMNS, RANGES, TARGET_COLUMN
from fraud_detection.schemas import TransactionFeatures
from fraud_detection.validate import main, validate_csv, validate_dataframe


def _make_valid_df(rows: int = 20, *, include_target: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    data = {col: rng.normal(0.0, 1.0, size=rows) for col in FEATURE_COLUMNS}
    data["Time"] = np.linspace(0.0, 1000.0, rows)
    data["Amount"] = np.linspace(1.0, 250.0, rows)
    if include_target:
        data[TARGET_COLUMN] = [0] * (rows // 2) + [1] * (rows - rows // 2)
    return pd.DataFrame(data)


def test_validate_dataframe_accepts_valid_train_and_test() -> None:
    assert validate_dataframe(_make_valid_df(include_target=True), require_target=True) == []
    assert validate_dataframe(_make_valid_df(include_target=False), require_target=False) == []


def test_validate_dataframe_rejects_out_of_range_and_bad_target() -> None:
    df = _make_valid_df(include_target=True)
    df.loc[0, "Amount"] = RANGES["Amount"][1] + 5000.0
    df.loc[1, TARGET_COLUMN] = 9
    violations = validate_dataframe(df, require_target=True)
    assert any("Amount outside" in v for v in violations)
    assert any("invalid class values" in v for v in violations)


def test_validate_dataframe_rejects_nulls_and_missing_columns() -> None:
    df = _make_valid_df(include_target=True)
    df.loc[0, "V1"] = np.nan
    assert any("V1 has 1 null" in v for v in validate_dataframe(df, require_target=True))

    df_missing = _make_valid_df(include_target=True).drop(columns=["V28"])
    assert any("missing columns: V28" in v for v in validate_dataframe(df_missing))


def test_model_validate_cli_pass_and_fail(tmp_path: Path) -> None:
    good_csv = tmp_path / "good_train.csv"
    _make_valid_df(include_target=True).to_csv(good_csv, index=False)
    report = validate_csv(good_csv, require_target=True)
    assert report["status"] == "valid" and report["rows"] == 20
    assert main([str(good_csv)]) == 0

    good_test_csv = tmp_path / "good_test.csv"
    _make_valid_df(include_target=False).to_csv(good_test_csv, index=False)
    assert main([str(good_test_csv), "--no-target"]) == 0

    bad_csv = tmp_path / "bad_train.csv"
    bad_df = _make_valid_df(include_target=True)
    bad_df.loc[0, "Time"] = -5.0
    bad_df.to_csv(bad_csv, index=False)
    assert main([str(bad_csv)]) == 1


def test_fastapi_schema_enforces_same_schema_ranges() -> None:
    df = _make_valid_df(rows=1, include_target=False)
    row = {col: float(df.iloc[0][col]) for col in FEATURE_COLUMNS}
    assert TransactionFeatures(**row).Amount == pytest.approx(row["Amount"])

    out_of_range = dict(row, Amount=RANGES["Amount"][1] + 1.0)
    with pytest.raises(ValidationError):
        TransactionFeatures(**out_of_range)

    out_of_range_v1 = dict(row, V1=RANGES["V1"][1] + 10.0)
    with pytest.raises(ValidationError):
        TransactionFeatures(**out_of_range_v1)
