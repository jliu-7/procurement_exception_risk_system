"""Visualization utilities for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a bar chart comparing selected model metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = ["precision", "recall", "f1", "roc_auc", "average_precision"]
    ax = metrics_df[selected].plot(kind="bar", figsize=(9, 5))
    ax.set_title("Model comparison on procurement exception prediction")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_curves(models: dict, x_test, y_test, output_dir: str | Path) -> None:
    """Save ROC and precision-recall curves for fitted models."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, x_test, y_test, name=name, ax=ax)
    ax.set_title("ROC curve")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, x_test, y_test, name=name, ax=ax)
    ax.set_title("Precision-recall curve")
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close(fig)
