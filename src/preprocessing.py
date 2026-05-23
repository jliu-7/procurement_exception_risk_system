"""Preprocessing utilities for model training and evaluation."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "exception_flag"
ID_COLUMNS = ["case_id"]
CATEGORICAL_FEATURES = ["category", "procurement_method", "department", "supplier_region"]
NUMERIC_FEATURES = [
    "contract_value",
    "supplier_past_awards",
    "supplier_late_delivery_rate",
    "bidder_count",
    "planned_duration_days",
    "specification_changes",
    "urgent_purchase",
    "missing_documents",
    "review_rounds",
    "days_since_last_status_update",
    "approval_queue_days",
    "vendor_master_data_warnings",
]


def split_features_target(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split case data into training and test sets."""
    missing = set([TARGET, *CATEGORICAL_FEATURES, *NUMERIC_FEATURES]) - set(df.columns)
    if missing:
        raise ValueError(f"Input data are missing required columns: {sorted(missing)}")

    x = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES].copy()
    y = df[TARGET].copy()
    return train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=y)


def build_preprocessor() -> ColumnTransformer:
    """Create a reusable preprocessing transformer for mixed feature types."""
    categorical_pipe = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )
    numeric_pipe = Pipeline(steps=[("scaler", StandardScaler())])

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
            ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ]
    )
