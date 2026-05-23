"""Run the reproducible procurement exception risk experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this script from the repository root without installing a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_procurement_data
from src.evaluation import evaluate_classifier, metrics_to_frame
from src.model import build_improved_model
from src.preprocessing import split_features_target
from src.visualization import plot_curves, plot_metric_comparison


def main() -> None:
    """Generate data, train models, evaluate them, and write outputs."""
    output_dir = ROOT / "outputs"
    data_dir = ROOT / "data"
    output_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    data_path = data_dir / "synthetic_procurement_cases.csv"
    df = generate_synthetic_procurement_data(n_records=2500, random_state=42, output_path=data_path)
    x_train, x_test, y_train, y_test = split_features_target(df)

    models = {
        "baseline_prior": build_baseline_model(),
        "improved_random_forest": build_improved_model(random_state=42),
    }

    fitted = {}
    metrics = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted[name] = model
        metrics[name] = evaluate_classifier(model, x_test, y_test)

    metrics_df = metrics_to_frame(metrics)
    metrics_path = output_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path)

    plot_metric_comparison(metrics_df, output_dir / "metric_comparison.png")
    plot_curves(fitted, x_test, y_test, output_dir)

    print("Experiment complete.")
    print(f"Synthetic data: {data_path.relative_to(ROOT)}")
    print(f"Metrics: {metrics_path.relative_to(ROOT)}")
    print(metrics_df)


if __name__ == "__main__":
    main()
