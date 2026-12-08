"""Tests for synthetic dataset generation, episode splitting, model training, and loading."""

from pathlib import Path

import pandas as pd

from app.config import Settings
from app.detection.ml_inference import LeakageMLPredictor
from app.preprocessing.features import FEATURE_NAMES
from app.schemas.common import LeakClass
from training.generate_dataset import generate_and_save_dataset
from training.train_models import train_and_save_models


def test_episode_split_and_training_roundtrip(tmp_path: Path) -> None:
    """Verify train/val/test episode isolation and model artifact roundtrip."""
    settings = Settings(artifacts_dir=tmp_path, environment="test")

    manifest = generate_and_save_dataset(
        settings=settings,
        episodes_per_scenario=5,
        base_seed=101,
        duration_sec=120,
        sampling_interval_sec=5.0,
    )
    assert manifest["data_source_type"] == "SIMULATED"

    feat_df = pd.read_csv(tmp_path / "feature_windows_dataset.csv")
    train_eps = set(feat_df[feat_df["split"] == "train"]["episode_id"])
    val_eps = set(feat_df[feat_df["split"] == "val"]["episode_id"])
    test_eps = set(feat_df[feat_df["split"] == "test"]["episode_id"])

    # Strict episode-level split invariant: zero episode overlap across splits
    assert train_eps.isdisjoint(val_eps)
    assert train_eps.isdisjoint(test_eps)
    assert val_eps.isdisjoint(test_eps)

    meta = train_and_save_models(settings=settings, random_state=42)
    assert meta["feature_count"] == len(FEATURE_NAMES)
    assert (tmp_path / "leakage_model_bundle.joblib").exists()
    assert (tmp_path / "leakage_model_metadata.json").exists()

    predictor = LeakageMLPredictor(
        bundle_path=settings.model_bundle_path,
        metadata_path=settings.model_metadata_path,
    )
    assert predictor.models_loaded is True

    sample_vec = feat_df[list(FEATURE_NAMES)].iloc[0].to_numpy()
    result = predictor.predict(sample_vec)
    assert result is not None
    assert result.predicted_leak_class in set(LeakClass)
    assert set(result.class_probabilities.keys()) == {
        "NO_LEAK",
        "SLOW_LEAK",
        "MODERATE_LEAK",
        "CRITICAL_LEAK",
    }
    assert 0.0 <= result.anomaly_score <= 1.0
