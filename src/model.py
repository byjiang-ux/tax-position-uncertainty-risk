"""Knowledge-guided improved model."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor


def build_knowledge_guided_model(random_state: int = 42) -> tuple[Pipeline, list[str]]:
    """Create a model that augments structured features with rule-based text signals."""
    preprocessor, feature_columns = build_preprocessor(include_knowledge_features=True)
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])
    return pipeline, feature_columns


def get_feature_names(model: Pipeline) -> list[str]:
    """Return transformed feature names from a fitted pipeline."""
    preprocessor = model.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())
