"""Synthetic data generator for procurement business-system exception risk.

The generated records represent procurement cases moving through a public-sector
business workflow. The target label indicates whether the case later experiences
an exception: a delayed award, material change order, or manual escalation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

CATEGORIES = ["IT services", "construction", "medical supplies", "office goods", "logistics"]
METHODS = ["open_tender", "limited_tender", "single_source", "framework_calloff"]
DEPARTMENTS = ["transport", "health", "education", "finance", "public_works"]
SUPPLIER_REGIONS = ["local", "regional", "national"]


def generate_synthetic_procurement_data(
    n_records: int = 2500,
    random_state: int = 42,
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic procurement workflow dataset.

    Parameters
    ----------
    n_records:
        Number of procurement cases to generate.
    random_state:
        Seed for reproducibility.
    output_path:
        Optional CSV path. If provided, the generated data are written there.

    Returns
    -------
    pandas.DataFrame
        Synthetic case-level procurement records with an ``exception_flag`` target.
    """
    rng = np.random.default_rng(random_state)

    category = rng.choice(CATEGORIES, size=n_records, p=[0.24, 0.22, 0.18, 0.20, 0.16])
    method = rng.choice(METHODS, size=n_records, p=[0.55, 0.20, 0.10, 0.15])
    department = rng.choice(DEPARTMENTS, size=n_records)
    supplier_region = rng.choice(SUPPLIER_REGIONS, size=n_records, p=[0.44, 0.34, 0.22])

    base_amount = rng.lognormal(mean=10.2, sigma=0.85, size=n_records)
    amount_multiplier = np.where(category == "construction", 1.8, 1.0)
    contract_value = np.round(base_amount * amount_multiplier, 2)

    supplier_past_awards = rng.poisson(lam=5, size=n_records)
    supplier_late_delivery_rate = np.clip(rng.beta(a=2.0, b=8.0, size=n_records), 0, 1)
    bidder_count = np.maximum(1, rng.poisson(lam=4, size=n_records))
    planned_duration_days = np.round(rng.normal(loc=90, scale=35, size=n_records)).astype(int)
    planned_duration_days = np.clip(planned_duration_days, 15, 240)

    specification_changes = rng.poisson(lam=0.8, size=n_records)
    urgent_purchase = rng.binomial(1, p=0.15, size=n_records)
    missing_documents = rng.poisson(lam=0.45, size=n_records)
    review_rounds = 1 + rng.poisson(lam=1.3, size=n_records)

    # Business-system signals that might be available before award completion.
    days_since_last_status_update = np.clip(rng.normal(7, 5, n_records), 0, 45)
    approval_queue_days = np.clip(rng.gamma(shape=2.0, scale=3.5, size=n_records), 0, 50)
    vendor_master_data_warnings = rng.binomial(1, p=0.10, size=n_records)

    risk_score = (
        -2.2
        + 0.55 * (method == "single_source")
        + 0.35 * (method == "limited_tender")
        + 0.48 * (category == "construction")
        + 0.38 * urgent_purchase
        + 0.16 * missing_documents
        + 0.20 * specification_changes
        + 0.10 * review_rounds
        + 1.35 * supplier_late_delivery_rate
        - 0.10 * np.log1p(bidder_count)
        + 0.22 * np.log1p(contract_value / 100_000)
        + 0.025 * approval_queue_days
        + 0.018 * days_since_last_status_update
        + 0.36 * vendor_master_data_warnings
        + rng.normal(0, 0.55, n_records)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    exception_flag = rng.binomial(1, probability)

    df = pd.DataFrame(
        {
            "case_id": [f"PC-{i:05d}" for i in range(1, n_records + 1)],
            "category": category,
            "procurement_method": method,
            "department": department,
            "supplier_region": supplier_region,
            "contract_value": contract_value,
            "supplier_past_awards": supplier_past_awards,
            "supplier_late_delivery_rate": np.round(supplier_late_delivery_rate, 3),
            "bidder_count": bidder_count,
            "planned_duration_days": planned_duration_days,
            "specification_changes": specification_changes,
            "urgent_purchase": urgent_purchase,
            "missing_documents": missing_documents,
            "review_rounds": review_rounds,
            "days_since_last_status_update": np.round(days_since_last_status_update, 1),
            "approval_queue_days": np.round(approval_queue_days, 1),
            "vendor_master_data_warnings": vendor_master_data_warnings,
            "exception_flag": exception_flag,
        }
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    generate_synthetic_procurement_data(output_path="data/synthetic_procurement_cases.csv")
    print("Wrote data/synthetic_procurement_cases.csv")
