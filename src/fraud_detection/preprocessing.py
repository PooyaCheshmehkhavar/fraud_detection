"""Data loading and preprocessing utilities matching ML/fraud_detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    feature_columns: list[str]
    stats: dict[str, Any]


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str],
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Sequentially filter outliers using the IQR rule, matching the notebook."""
    df_clean = df.copy()
    for col in columns:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
    return df_clean


def _filter_non_fraud_outliers(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    iqr_multiplier: float,
) -> pd.DataFrame:
    true_tx = df[df[target_col] == 0.0]
    fraud_tx = df[df[target_col] == 1.0]
    true_tx_clean = remove_outliers_iqr(true_tx, feature_columns, iqr_multiplier=iqr_multiplier)
    return pd.concat([true_tx_clean, fraud_tx], axis=0)


def prepare_splits(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
    outlier_cfg: dict[str, Any] | None = None,
) -> DatasetSplits:
    """Prepare train/validation splits with configurable IQR outlier removal."""
    outlier_cfg = outlier_cfg or {}
    outlier_enabled = bool(outlier_cfg.get("enabled", True))
    iqr_multiplier = float(outlier_cfg.get("iqr_multiplier", 1.5))
    outlier_scope = str(outlier_cfg.get("scope", "full"))

    if outlier_scope not in {"full", "train_only"}:
        raise ValueError(
            f"Unsupported outlier_removal.scope={outlier_scope!r}; expected 'full' or 'train_only'."
        )

    feature_columns = [c for c in df.columns if c != target_col]
    raw_rows = len(df)
    raw_fraud_count = int((df[target_col] == 1.0).sum())

    if outlier_enabled and outlier_scope == "full":
        # Matches original notebook behavior: clean non-fraud rows before splitting.
        df_processed = _filter_non_fraud_outliers(df, feature_columns, target_col, iqr_multiplier)
        X = df_processed[feature_columns]
        y = df_processed[target_col]
        stratify_y = y if stratify else None
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
        )
    else:
        X = df[feature_columns]
        y = df[target_col]
        stratify_y = y if stratify else None
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
        )
        if outlier_enabled and outlier_scope == "train_only":
            train_df = X_train.copy()
            train_df[target_col] = y_train
            train_df = _filter_non_fraud_outliers(
                train_df, feature_columns, target_col, iqr_multiplier
            )
            X_train = train_df[feature_columns]
            y_train = train_df[target_col]

    stats = {
        "raw_rows": raw_rows,
        "raw_fraud_count": raw_fraud_count,
        "train_rows": len(X_train),
        "train_fraud_count": int((y_train == 1.0).sum()),
        "val_rows": len(X_val),
        "val_fraud_count": int((y_val == 1.0).sum()),
        "num_features": len(feature_columns),
    }

    return DatasetSplits(
        X_train=X_train,
        X_val=X_val,
        y_train=y_train,
        y_val=y_val,
        feature_columns=feature_columns,
        stats=stats,
    )
