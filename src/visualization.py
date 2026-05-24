"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(matrix, title: str, output_path: str | Path) -> None:
    """Save a confusion-matrix plot."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=np.array(matrix),
        display_labels=["lower uncertainty", "higher uncertainty"],
    )
    display.plot(values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_feature_importance(feature_names: list[str], coefficients, output_path: str | Path, top_n: int = 12) -> pd.DataFrame:
    """Save a coefficient-based feature-importance chart for a linear model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    coef = np.asarray(coefficients).ravel()
    importance = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef,
        "absolute_coefficient": np.abs(coef),
    }).sort_values("absolute_coefficient", ascending=False).head(top_n)

    plt.figure(figsize=(9, 5))
    plt.barh(importance["feature"][::-1], importance["coefficient"][::-1])
    plt.axvline(0, linewidth=1)
    plt.title("Top knowledge-guided model coefficients")
    plt.xlabel("Logistic regression coefficient")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    return importance
