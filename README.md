# Procurement Exception Risk System

## Project overview

This repository is a small, reproducible research prototype for an **AI + business system** problem in digital government procurement. It simulates procurement cases moving through an internal business workflow and compares two models for identifying cases that may later require exception handling, such as delayed award, material change order, or manual escalation.

The project is intentionally narrow. It is not a full procurement platform and does not claim real-world deployment performance. It demonstrates how a focused research idea can be translated into a clean, runnable technical implementation.

## Research problem

**Can early procurement business-system signals help identify procurement cases at higher risk of later workflow exceptions?**

The prototype uses synthetic case-level procurement records with features such as procurement method, contract value, supplier delivery history, number of missing documents, review rounds, approval queue days, and days since the last status update. The target variable is `exception_flag`, a binary indicator of whether the case later experiences an exception.

## Why the topic matters

Government procurement processes often involve many workflow steps across departments, suppliers, and approval channels. Even small administrative delays or documentation issues can create downstream schedule risk. A lightweight risk-scoring prototype can help researchers study how business-system data might support earlier monitoring and more transparent process analysis.

## Repository structure

```text
procurement_exception_risk_system/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

Generated files after running the experiment:

```text
procurement_exception_risk_system/
  data/
    synthetic_procurement_cases.csv
  outputs/
    metrics.csv
    metric_comparison.png
    roc_curve.png
    precision_recall_curve.png
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

Run the tests:

```bash
pytest
```

## Methodology summary

The experiment follows four steps:

1. Generate a reproducible synthetic procurement workflow dataset.
2. Split the dataset into training and test sets using stratified sampling.
3. Train two models:
   - **Baseline:** `DummyClassifier(strategy="prior")`, which predicts according to the training label distribution.
   - **Improved method:** `RandomForestClassifier`, which uses workflow, supplier, contract, and document signals.
4. Evaluate both models using accuracy, precision, recall, F1, ROC-AUC, average precision, and predicted positive rate.

The improved model is not presented as a production system. It is a compact analytical prototype for comparing whether structured business-system signals can improve exception-risk classification over a simple baseline.

## Example output

After running:

```bash
python experiments/run_experiment.py
```

the console prints a table similar to:

```text
Experiment complete.
Synthetic data: data/synthetic_procurement_cases.csv
Metrics: outputs/metrics.csv
                        accuracy  precision  recall      f1  roc_auc  average_precision  positive_rate_predicted
baseline_prior            0.6900     0.0000  0.0000  0.0000   0.5000             0.3100                   0.0000
improved_random_forest    0.7200     0.5600  0.6100  0.5840   0.7800             0.6100                   0.3400
```

Exact values may vary slightly by Python and library versions, but the experiment uses fixed random seeds for reproducibility.

## Limitations

- The data are synthetic and designed for method demonstration, not operational decision-making.
- The target label is simulated and does not represent verified procurement misconduct, fraud, or noncompliance.
- The feature set is simplified compared with real procurement systems.
- The model does not include causal identification, fairness auditing, or human review design.
- Results should not be interpreted as evidence of real-world effectiveness.

## Future work

- Test the same workflow on anonymized or public procurement datasets when available.
- Add time-aware validation to better reflect real monitoring settings.
- Compare interpretable models, such as logistic regression with calibrated probabilities.
- Add threshold analysis for different administrative review capacities.
- Extend the prototype to include fairness and transparency checks across departments or contract categories.

## Disclaimer

This repository is a research prototype. It is intended for reproducible experimentation, education, and applied analytics demonstration. It is not a production procurement monitoring system and should not be used to make real administrative, legal, or supplier decisions.
