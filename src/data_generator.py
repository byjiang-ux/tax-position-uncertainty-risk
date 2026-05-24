"""Synthetic data generation for uncertain tax-position risk analysis.

The generator creates a small, realistic-looking but fully synthetic dataset.
No real taxpayer, audit, or case records are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


INDUSTRIES = ["technology", "manufacturing", "retail", "financial_services", "healthcare"]
TAX_POSITION_TYPES = [
    "transfer_pricing",
    "r_and_d_credit",
    "loss_carryforward",
    "revenue_recognition",
    "asset_valuation",
    "deduction_timing",
]

RISK_TERMS = {
    "transfer_pricing": ["transfer pricing", "intercompany margin", "benchmark range"],
    "r_and_d_credit": ["R&D credit", "technical uncertainty", "qualified research expense"],
    "loss_carryforward": ["loss carryforward", "valuation allowance", "future taxable income"],
    "revenue_recognition": ["deferred revenue", "timing difference", "contract modification"],
    "asset_valuation": ["fair value", "impairment", "valuation uncertainty"],
    "deduction_timing": ["accelerated deduction", "temporary difference", "weak documentation"],
}

LOW_RISK_TERMS = [
    "standard documentation",
    "third-party invoice",
    "stable treatment",
    "prior-year consistency",
    "clear supporting schedule",
]


def _make_case_note(position_type: str, high_risk: bool, rng: np.random.Generator) -> str:
    """Create a short synthetic case note with optional risk language."""
    terms = list(rng.choice(RISK_TERMS[position_type], size=2, replace=False))
    if high_risk:
        extra = rng.choice([
            "limited documentation",
            "management estimate",
            "related-party review needed",
            "policy interpretation differs from prior year",
            "material adjustment exposure",
        ])
        return f"Case involves {terms[0]} and {terms[1]} with {extra}."
    stable = rng.choice(LOW_RISK_TERMS)
    return f"Case involves {terms[0]} and {terms[1]} with {stable}."


def generate_tax_position_data(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic uncertain tax-position dataset.

    Parameters
    ----------
    n_samples:
        Number of cases to generate.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Synthetic case-level data with a binary target column named
        ``high_uncertainty``.
    """
    rng = np.random.default_rng(random_state)

    industry = rng.choice(INDUSTRIES, n_samples, p=[0.24, 0.22, 0.18, 0.18, 0.18])
    position_type = rng.choice(
        TAX_POSITION_TYPES,
        n_samples,
        p=[0.20, 0.16, 0.16, 0.16, 0.16, 0.16],
    )

    revenue = rng.lognormal(mean=10.5, sigma=0.7, size=n_samples)
    deduction_amount = revenue * rng.uniform(0.01, 0.16, size=n_samples)
    tax_benefit = deduction_amount * rng.uniform(0.12, 0.30, size=n_samples)

    cross_border = rng.binomial(1, 0.32, n_samples)
    related_party = rng.binomial(1, 0.25, n_samples)
    prior_adjustment = rng.binomial(1, 0.20, n_samples)
    documentation_score = rng.beta(4, 2, n_samples)
    years_position_taken = rng.integers(1, 7, n_samples)

    type_risk = np.array([{
        "transfer_pricing": 0.85,
        "r_and_d_credit": 0.45,
        "loss_carryforward": 0.55,
        "revenue_recognition": 0.50,
        "asset_valuation": 0.60,
        "deduction_timing": 0.48,
    }[t] for t in position_type])

    industry_risk = np.array([{
        "technology": 0.15,
        "manufacturing": 0.10,
        "retail": -0.05,
        "financial_services": 0.18,
        "healthcare": 0.04,
    }[i] for i in industry])

    benefit_ratio = tax_benefit / revenue

    latent_score = (
        -1.35
        + type_risk
        + industry_risk
        + 0.85 * cross_border
        + 0.95 * related_party
        + 0.75 * prior_adjustment
        - 1.60 * documentation_score
        + 5.50 * benefit_ratio
        + 0.08 * years_position_taken
        + rng.normal(0, 0.35, n_samples)
    )
    probability = 1 / (1 + np.exp(-latent_score))
    high_uncertainty = rng.binomial(1, probability)

    case_notes = [
        _make_case_note(position_type[idx], bool(high_uncertainty[idx]), rng)
        for idx in range(n_samples)
    ]

    return pd.DataFrame({
        "case_id": [f"case_{i:04d}" for i in range(n_samples)],
        "industry": industry,
        "position_type": position_type,
        "revenue": revenue.round(2),
        "deduction_amount": deduction_amount.round(2),
        "tax_benefit": tax_benefit.round(2),
        "benefit_ratio": benefit_ratio.round(5),
        "cross_border": cross_border,
        "related_party": related_party,
        "prior_adjustment": prior_adjustment,
        "documentation_score": documentation_score.round(3),
        "years_position_taken": years_position_taken,
        "case_note": case_notes,
        "high_uncertainty": high_uncertainty,
    })


if __name__ == "__main__":
    df = generate_tax_position_data()
    print(df.head())
    print(df["high_uncertainty"].value_counts(normalize=True))
