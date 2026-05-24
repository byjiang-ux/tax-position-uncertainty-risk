"""Structured-data-only baseline model."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_baseline_model(random_state: int = 42) -> tuple[Pipeline, list[str]]:
    """Create a baseline pipeline using only structured features."""
    preprocessor, feature_columns = build_preprocessor(include_knowledge_features=False)
    classifier = LogisticRegression(max_iter=1000, random_state=random_state)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])
    return pipeline, feature_columns
