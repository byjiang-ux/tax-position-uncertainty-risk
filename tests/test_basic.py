"""Basic tests for the research prototype."""

from src.data_generator import generate_tax_position_data
from src.preprocessing import add_knowledge_features
from src.baseline import build_baseline_model
from src.model import build_knowledge_guided_model


def test_data_generator_shape_and_target():
    df = generate_tax_position_data(n_samples=50, random_state=1)
    assert len(df) == 50
    assert "high_uncertainty" in df.columns
    assert set(df["high_uncertainty"].unique()).issubset({0, 1})


def test_knowledge_features_are_added():
    df = generate_tax_position_data(n_samples=20, random_state=2)
    df2 = add_knowledge_features(df)
    assert "knowledge_signal_count" in df2.columns
    assert df2["knowledge_signal_count"].min() >= 0


def test_models_return_feature_lists():
    baseline, baseline_features = build_baseline_model()
    kg_model, kg_features = build_knowledge_guided_model()
    assert baseline is not None
    assert kg_model is not None
    assert "case_note" not in baseline_features
    assert len(kg_features) > len(baseline_features)
