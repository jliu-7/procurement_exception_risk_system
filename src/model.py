"""Improved model for procurement business-system exception risk scoring."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_improved_model(random_state: int = 42) -> Pipeline:
    """Return a lightweight tree-based risk model.

    Random forest is used because it can capture nonlinear relationships among
    workflow signals while remaining easy to run on a laptop.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=8,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
