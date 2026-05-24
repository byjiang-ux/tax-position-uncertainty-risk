# Methodology

## Research design

This prototype studies a narrow binary-classification task: whether a synthetic uncertain tax-position case should be flagged as higher uncertainty. The project compares a structured-data-only baseline with a knowledge-guided model that adds transparent text-derived signals.

## Data

The dataset is generated synthetically in `src/data_generator.py`. It contains case-level records with:

- industry;
- tax-position type;
- revenue;
- deduction amount;
- estimated tax benefit;
- cross-border indicator;
- related-party indicator;
- prior-adjustment indicator;
- documentation score;
- number of years the position has been taken;
- short case note;
- binary target label.

Synthetic data is used because real uncertain tax-position records are confidential and may contain legally or commercially sensitive information.

## Label construction

The synthetic label is generated from a latent risk score. The score increases when a case has characteristics often associated with greater uncertainty, such as related-party transactions, cross-border elements, prior adjustments, larger benefit ratios, weaker documentation, or position types involving valuation and transfer-pricing ambiguity.

This label is not a real audit outcome. It is an experimental target for reproducibility.

## Baseline model

The baseline model uses logistic regression with:

- standardized numerical features;
- one-hot encoded categorical features;
- no text-derived knowledge features.

This provides a simple benchmark for whether tabular data alone can classify higher-uncertainty cases.

## Improved model

The improved model also uses logistic regression, but it adds knowledge-guided indicators extracted from case notes. Examples include mentions of:

- transfer pricing;
- weak documentation;
- related-party review;
- valuation uncertainty;
- timing differences;
- material adjustment exposure.

These features are intentionally simple and interpretable. The purpose is to test whether explicit domain signals can improve a lightweight classifier without using a heavy deep learning framework.

## Evaluation

The experiment reports:

- accuracy;
- precision;
- recall;
- F1 score;
- ROC-AUC;
- confusion matrices;
- coefficient-based feature-importance summary.

The experiment uses a fixed random seed and a stratified train/test split to support reproducibility.

## Interpretation

The improved model should not be interpreted as a tax-audit decision engine. Its value is methodological: it shows how structured features and transparent knowledge features can be combined in an applied analytics prototype.
