"""Baseline model for procurement exception classification."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_baseline_model() -> Pipeline:
    """Return a majority-class baseline with the same preprocessing interface.

    This baseline answers a simple question: does the improved model do better
    than always predicting according to the training distribution?
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", DummyClassifier(strategy="prior", random_state=42)),
        ]
    )
