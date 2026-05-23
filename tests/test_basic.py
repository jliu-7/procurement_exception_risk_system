"""Basic smoke tests for the research prototype."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_procurement_data
from src.evaluation import evaluate_classifier
from src.model import build_improved_model
from src.preprocessing import split_features_target


def test_data_generator_has_expected_columns():
    df = generate_synthetic_procurement_data(n_records=100, random_state=7)
    assert "exception_flag" in df.columns
    assert "contract_value" in df.columns
    assert len(df) == 100
    assert set(df["exception_flag"].unique()).issubset({0, 1})


def test_models_fit_and_evaluate():
    df = generate_synthetic_procurement_data(n_records=250, random_state=11)
    x_train, x_test, y_train, y_test = split_features_target(df, test_size=0.3, random_state=11)

    for builder in [build_baseline_model, build_improved_model]:
        model = builder()
        model.fit(x_train, y_train)
        metrics = evaluate_classifier(model, x_test, y_test)
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["roc_auc"] <= 1.0
