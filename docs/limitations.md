# Limitations

This project is intentionally small and should be interpreted as a research prototype only.

## Synthetic data

The dataset is simulated. It reflects plausible procurement workflow patterns, but it is not derived from an actual government procurement system. Therefore, the reported metrics do not estimate real-world performance.

## Simplified target definition

The target variable represents a broad workflow exception, such as delayed award, material change order, or manual escalation. In real systems, these outcomes may have different causes and should not always be modeled as one combined label.

## Limited feature scope

The prototype uses a compact set of case-level features. Real procurement systems may include text documents, audit logs, budget records, supplier networks, time-stamped events, and policy-specific fields.

## No causal claims

The model is predictive, not causal. A feature associated with exception risk should not be interpreted as the cause of an exception.

## No production decision support

The prototype does not include governance safeguards, human review workflows, calibration monitoring, security controls, or model drift detection. It should not be used to make real administrative or supplier decisions.

## Future improvements

Future versions could include time-aware validation, calibration, interpretability tools, fairness checks, and experiments on public or anonymized procurement datasets.
