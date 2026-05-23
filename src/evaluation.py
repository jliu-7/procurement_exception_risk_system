"""Evaluation utilities for procurement exception prediction."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _positive_scores(model, x):
    """Return positive-class scores for classifiers with or without predict_proba."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    return model.predict(x)


def evaluate_classifier(model, x_test, y_test, threshold: float = 0.5) -> Dict[str, float]:
    """Evaluate a fitted classifier using threshold and ranking metrics."""
    y_score = _positive_scores(model, x_test)
    y_pred = (y_score >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
        "average_precision": average_precision_score(y_test, y_score),
        "positive_rate_predicted": float(np.mean(y_pred)),
    }


def metrics_to_frame(metrics_by_model: Dict[str, Dict[str, float]]):
    """Convert nested metric dictionaries into a rounded DataFrame."""
    import pandas as pd

    return pd.DataFrame(metrics_by_model).T.round(4)
