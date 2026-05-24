# Tax Position Uncertainty Risk

A lightweight research prototype for classifying uncertain tax positions from synthetic structured and short-text audit records.

## Project overview

This repository implements a small, reproducible Python prototype for analyzing uncertain tax positions. It generates a synthetic dataset of tax-position cases with financial indicators, policy-rule indicators, and short textual descriptions. The project compares:

1. a **baseline model** using only structured numerical and categorical features; and  
2. an **improved knowledge-guided model** that combines structured features with rule-based tax-domain signals extracted from text.

The goal is not to automate tax judgment. The goal is to demonstrate how research ideas about tax analytics, financial forensics, and interpretable decision support can be translated into a transparent technical implementation.

## Research problem

**Can lightweight knowledge-guided features improve the classification of uncertain tax-position risk compared with a structured-data-only baseline?**

The task is a binary classification problem: predict whether a tax position should be flagged as higher uncertainty based on synthetic case information.

## Why the topic matters

Uncertain tax positions often involve incomplete evidence, ambiguous treatment, related-party transactions, transfer-pricing issues, deductions, timing differences, or aggressive interpretations of tax rules. These cases require careful review rather than blind automation. A small prototype can help test whether explicit domain signals, even when simple, add value beyond generic tabular modeling.

## Repository structure

```text
tax-position-uncertainty-risk/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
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

## Installation

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

The script will:

1. generate synthetic tax-position cases;
2. train a structured-data baseline;
3. train a knowledge-guided improved model;
4. evaluate both models;
5. save metrics, predictions, and plots under `outputs/`.

## Methodology summary

The prototype uses synthetic data because real tax-audit and taxpayer-position records are sensitive and often not publicly available. Each generated case contains:

- monetary values such as revenue, deduction amount, and tax benefit;
- organizational and transaction indicators such as industry, cross-border status, and related-party status;
- short case notes containing risk-related language;
- a synthetic label indicating higher or lower uncertainty.

The baseline model uses logistic regression on structured features. The improved model adds transparent knowledge-guided text indicators such as whether the description mentions transfer pricing, related-party transactions, weak documentation, valuation uncertainty, loss carryforwards, or timing differences.

Evaluation uses accuracy, precision, recall, F1 score, ROC-AUC, a confusion matrix, and a feature-importance summary based on logistic-regression coefficients.

## Example output

After running the experiment, example console output will look similar to:

```text
Baseline metrics:
  accuracy: 0.80
  precision: 0.76
  recall: 0.71
  f1: 0.73
  roc_auc: 0.86

Knowledge-guided model metrics:
  accuracy: 0.86
  precision: 0.82
  recall: 0.81
  f1: 0.81
  roc_auc: 0.91
```

Exact values may vary slightly depending on Python and library versions, but the random seed is fixed for reproducibility.

## Outputs

The experiment creates:

```text
outputs/
  synthetic_tax_positions.csv
  metrics.json
  predictions.csv
  confusion_matrix_baseline.png
  confusion_matrix_knowledge_guided.png
  feature_importance_knowledge_guided.png
```

## Limitations

This is a research prototype. It uses synthetic data and simplified labels. It should not be used for legal, accounting, tax, or compliance decisions. The rules used here are illustrative and designed for methodological demonstration.

## Future work

Possible extensions include:

- replacing synthetic data with properly anonymized historical case data;
- adding calibration analysis for risk scores;
- comparing additional interpretable models;
- incorporating human-review feedback loops;
- testing robustness across industries, transaction types, and policy regimes.

## Disclaimer

This repository is a research prototype for technical demonstration. It does not provide tax advice, legal advice, audit conclusions, or compliance recommendations.
