"""Preprocessing utilities for baseline and knowledge-guided models."""

from __future__ import annotations

import re
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "revenue",
    "deduction_amount",
    "tax_benefit",
    "benefit_ratio",
    "cross_border",
    "related_party",
    "prior_adjustment",
    "documentation_score",
    "years_position_taken",
]

CATEGORICAL_FEATURES = ["industry", "position_type"]

KNOWLEDGE_PATTERNS = {
    "mentions_transfer_pricing": r"transfer pricing|intercompany|benchmark",
    "mentions_weak_documentation": r"limited documentation|weak documentation",
    "mentions_related_party_review": r"related-party",
    "mentions_estimate_or_valuation": r"management estimate|fair value|valuation uncertainty|impairment",
    "mentions_timing_difference": r"timing difference|deferred revenue|temporary difference",
    "mentions_material_exposure": r"material adjustment exposure",
}


def add_knowledge_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add transparent rule-based indicators from short case notes."""
    output = df.copy()
    notes = output["case_note"].fillna("").str.lower()

    for feature_name, pattern in KNOWLEDGE_PATTERNS.items():
        output[feature_name] = notes.apply(lambda text: int(bool(re.search(pattern, text))))

    output["knowledge_signal_count"] = output[list(KNOWLEDGE_PATTERNS)].sum(axis=1)
    return output


def build_preprocessor(include_knowledge_features: bool = False) -> Tuple[ColumnTransformer, List[str]]:
    """Build a scikit-learn preprocessor and return its input feature list."""
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    numeric_features = list(NUMERIC_FEATURES)

    if include_knowledge_features:
        knowledge_features = list(KNOWLEDGE_PATTERNS.keys()) + ["knowledge_signal_count"]
        feature_columns = feature_columns + knowledge_features
        numeric_features = numeric_features + knowledge_features

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor, feature_columns


def split_features(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = "high_uncertainty",
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Split a dataframe into train and test partitions."""
    X = df[feature_columns]
    y = df[target_column]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
