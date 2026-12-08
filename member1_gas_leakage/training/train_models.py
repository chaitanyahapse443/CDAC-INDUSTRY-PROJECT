"""Train Isolation Forest anomaly detector and Random Forest leakage classifier."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import Settings, get_settings
from app.preprocessing.features import FEATURE_NAMES

MODEL_VERSION = "m1-hybrid-v1.0.0"


def train_and_save_models(
    settings: Settings,
    dataset_path: Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train both Member 1 ML models on synthetic training episodes and persist artifacts."""
    artifacts_dir = settings.resolved_artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    csv_path = dataset_path or (artifacts_dir / "feature_windows_dataset.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at {csv_path}. Run training/generate_dataset.py first."
        )

    df = pd.read_csv(csv_path)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    if train_df.empty:
        raise ValueError("Training split is empty.")

    x_train = train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_train = train_df["target_class"].to_numpy()

    # 1. Unsupervised Anomaly Detector trained ONLY on NO_LEAK and AMBIENT_SPIKE
    normal_mask = np.isin(y_train, ["NO_LEAK", "AMBIENT_SPIKE"])
    x_normal_train = x_train[normal_mask]
    if len(x_normal_train) < 10:
        raise ValueError("Insufficient normal/spike samples to train Isolation Forest.")

    anomaly_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.03,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    anomaly_pipeline.fit(x_normal_train)

    # Calibrate normalization bounds using training decision_function percentiles
    train_decisions = anomaly_pipeline.decision_function(x_train)
    low_bound = float(np.percentile(train_decisions, 2))
    high_bound = float(np.percentile(train_decisions, 98))
    if high_bound <= low_bound:
        high_bound = low_bound + 0.1

    # 2. Supervised Multi-Class Classifier (5 classes including AMBIENT_SPIKE)
    classifier_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=16,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    classifier_pipeline.fit(x_train, y_train)

    # Validation quick-check accuracy (full evaluation lives in training/evaluate.py)
    val_accuracy = None
    if not val_df.empty:
        x_val = val_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
        y_val = val_df["target_class"].to_numpy()
        val_accuracy = round(float(classifier_pipeline.score(x_val, y_val)), 4)

    # Disable multi-worker joblib dispatch for low-latency single-window inference
    anomaly_pipeline.named_steps["isolation_forest"].n_jobs = 1
    classifier_pipeline.named_steps["classifier"].n_jobs = 1

    bundle: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "anomaly_pipeline": anomaly_pipeline,
        "classifier_pipeline": classifier_pipeline,
        "anomaly_score_bounds": (low_bound, high_bound),
    }

    joblib.dump(bundle, settings.model_bundle_path)

    rf_model: RandomForestClassifier = classifier_pipeline.named_steps["classifier"]
    importances = sorted(
        zip(FEATURE_NAMES, rf_model.feature_importances_.tolist(), strict=True),
        key=lambda pair: pair[1],
        reverse=True,
    )

    metadata: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(UTC).isoformat(),
        "data_source_type": "SIMULATED",
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "train_window_count": int(len(train_df)),
        "val_window_count": int(len(val_df)),
        "train_normal_anomaly_count": int(len(x_normal_train)),
        "classifier_classes": list(classifier_pipeline.classes_),
        "validation_raw_accuracy": val_accuracy,
        "top_10_features": [
            {"feature": name, "importance": round(score, 4)} for name, score in importances[:10]
        ],
        "limitations": (
            "Models were trained exclusively on software-simulated LPG telemetry. "
            "Hardware deployment requires field calibration and domain validation."
        ),
    }
    settings.model_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Member 1 leakage detection ML models.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = get_settings()
    metadata = train_and_save_models(settings=settings, random_state=args.seed)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
