"""Run the full reproducible experiment.

Execute from the repository root:

    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.baseline import build_baseline_model
from src.data_generator import generate_tax_position_data
from src.evaluation import evaluate_classifier, make_prediction_frame, save_metrics
from src.model import build_knowledge_guided_model, get_feature_names
from src.preprocessing import add_knowledge_features, split_features
from src.visualization import plot_confusion_matrix, plot_feature_importance


def print_metric_block(name: str, metrics: dict) -> None:
    """Print a compact metric summary."""
    print(f"\n{name} metrics:")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"  {key}: {metrics[key]:.3f}")


def main() -> None:
    """Generate data, train models, evaluate results, and save outputs."""
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_tax_position_data(n_samples=1200, random_state=42)
    df = add_knowledge_features(df)
    df.to_csv(output_dir / "synthetic_tax_positions.csv", index=False)

    # Use case_id as a stable identifier for prediction output.
    df = df.set_index("case_id")

    baseline_model, baseline_features = build_baseline_model(random_state=42)
    X_train_base, X_test_base, y_train, y_test = split_features(df, baseline_features)
    baseline_model.fit(X_train_base, y_train)
    baseline_metrics = evaluate_classifier(baseline_model, X_test_base, y_test)

    kg_model, kg_features = build_knowledge_guided_model(random_state=42)
    X_train_kg, X_test_kg, _, _ = split_features(df, kg_features)
    kg_model.fit(X_train_kg, y_train)
    kg_metrics = evaluate_classifier(kg_model, X_test_kg, y_test)

    metrics = {
        "baseline_structured_only": baseline_metrics,
        "knowledge_guided": kg_metrics,
    }
    save_metrics(metrics, output_dir / "metrics.json")

    predictions = make_prediction_frame(kg_model, X_test_kg, y_test)
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    plot_confusion_matrix(
        baseline_metrics["confusion_matrix"],
        "Baseline structured-only model",
        output_dir / "confusion_matrix_baseline.png",
    )
    plot_confusion_matrix(
        kg_metrics["confusion_matrix"],
        "Knowledge-guided model",
        output_dir / "confusion_matrix_knowledge_guided.png",
    )

    feature_names = get_feature_names(kg_model)
    coefficients = kg_model.named_steps["classifier"].coef_[0]
    importance = plot_feature_importance(
        feature_names,
        coefficients,
        output_dir / "feature_importance_knowledge_guided.png",
    )
    importance.to_csv(output_dir / "feature_importance_knowledge_guided.csv", index=False)

    print_metric_block("Baseline", baseline_metrics)
    print_metric_block("Knowledge-guided model", kg_metrics)
    print(f"\nOutputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
