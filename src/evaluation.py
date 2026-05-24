"""Evaluation utilities for classification experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
    """Compute standard binary-classification metrics."""
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def save_metrics(metrics: Dict[str, object], output_path: str | Path) -> None:
    """Save metrics as formatted JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def make_prediction_frame(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Create a dataframe of labels, predictions, and risk scores."""
    return pd.DataFrame({
        "case_id": X_test.index,
        "actual_high_uncertainty": y_test.values,
        "predicted_high_uncertainty": model.predict(X_test),
        "risk_score": model.predict_proba(X_test)[:, 1],
    })
