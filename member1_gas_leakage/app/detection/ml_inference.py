"""ML model artifact loader and inference wrapper (Isolation Forest + Classifier)."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.preprocessing.features import FEATURE_NAMES
from app.schemas.common import LeakClass

logger = logging.getLogger(__name__)

PUBLIC_LEAK_CLASSES: tuple[str, ...] = (
    LeakClass.NO_LEAK.value,
    LeakClass.SLOW_LEAK.value,
    LeakClass.MODERATE_LEAK.value,
    LeakClass.CRITICAL_LEAK.value,
)


@dataclass(frozen=True)
class MLPredictionResult:
    """Normalized predictions from anomaly detector and supervised classifier."""

    predicted_leak_class: LeakClass
    class_probabilities: dict[str, float]
    anomaly_score: float
    transient_spike_detected: bool
    confidence: float


class LeakageMLPredictor:
    """Loads serialized scikit-learn pipelines and runs single-window inference."""

    def __init__(self, bundle_path: Path, metadata_path: Path) -> None:
        self.bundle_path = bundle_path
        self.metadata_path = metadata_path
        self.models_loaded: bool = False
        self.model_version: str = "rules-fallback-untrained"
        self._anomaly_pipeline: Any = None
        self._classifier_pipeline: Any = None
        self._anomaly_score_bounds: tuple[float, float] = (-0.35, 0.25)
        self._feature_names: tuple[str, ...] = FEATURE_NAMES
        self.load()

    def load(self) -> bool:
        """Load model bundle and metadata if available on disk."""
        if not self.bundle_path.exists():
            logger.warning(
                "Model bundle not found at %s; running in rules-only fallback mode.",
                self.bundle_path,
            )
            self.models_loaded = False
            return False

        try:
            bundle: dict[str, Any] = joblib.load(self.bundle_path)
            self._anomaly_pipeline = bundle["anomaly_pipeline"]
            self._classifier_pipeline = bundle["classifier_pipeline"]
            # Ensure single-sample inference avoids joblib parallel dispatch overhead
            if hasattr(self._anomaly_pipeline, "named_steps"):
                iso = self._anomaly_pipeline.named_steps.get("isolation_forest")
                if iso is not None and hasattr(iso, "n_jobs"):
                    iso.n_jobs = 1
            if hasattr(self._classifier_pipeline, "named_steps"):
                clf = self._classifier_pipeline.named_steps.get("classifier")
                if clf is not None and hasattr(clf, "n_jobs"):
                    clf.n_jobs = 1
            self._anomaly_score_bounds = tuple(bundle.get("anomaly_score_bounds", (-0.35, 0.25)))
            self._feature_names = tuple(bundle.get("feature_names", FEATURE_NAMES))
            self.model_version = str(bundle.get("model_version", "m1-hybrid-v1.0.0"))

            if self._feature_names != FEATURE_NAMES:
                raise ValueError(
                    "Loaded model feature_names do not match runtime FEATURE_NAMES."
                )

            if self.metadata_path.exists():
                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                self.model_version = str(meta.get("model_version", self.model_version))

            self.models_loaded = True
            logger.info("Loaded Member 1 ML model bundle version %s", self.model_version)
            return True
        except Exception:
            logger.exception("Failed to load ML model bundle from %s", self.bundle_path)
            self.models_loaded = False
            return False

    def predict(self, feature_vector: np.ndarray) -> MLPredictionResult | None:
        """Run anomaly scoring and supervised classification on a single feature vector."""
        if (
            not self.models_loaded
            or self._anomaly_pipeline is None
            or self._classifier_pipeline is None
        ):
            return None

        x = feature_vector.reshape(1, -1)

        # 1. Isolation Forest anomaly score normalized to [0, 1] (higher = more anomalous)
        decision_val = float(self._anomaly_pipeline.decision_function(x)[0])
        low_bound, high_bound = self._anomaly_score_bounds
        span = max(high_bound - low_bound, 1e-6)
        # decision_function > 0 means normal in sklearn IsolationForest; invert so 1.0 = anomalous
        anomaly_score = float(np.clip((high_bound - decision_val) / span, 0.0, 1.0))

        # 2. Supervised classifier probabilities (includes AMBIENT_SPIKE -> NO_LEAK mapping)
        probs_arr = self._classifier_pipeline.predict_proba(x)[0]
        raw_classes: list[str] = list(self._classifier_pipeline.classes_)
        raw_prob_map = {cls: float(prob) for cls, prob in zip(raw_classes, probs_arr, strict=True)}

        spike_prob = raw_prob_map.get("AMBIENT_SPIKE", 0.0)
        raw_top_class = max(raw_prob_map, key=lambda k: raw_prob_map[k])
        transient_spike = raw_top_class == "AMBIENT_SPIKE" or spike_prob >= 0.25

        public_probs: dict[str, float] = {
            LeakClass.NO_LEAK.value: round(
                raw_prob_map.get(LeakClass.NO_LEAK.value, 0.0) + spike_prob, 4
            ),
            LeakClass.SLOW_LEAK.value: round(raw_prob_map.get(LeakClass.SLOW_LEAK.value, 0.0), 4),
            LeakClass.MODERATE_LEAK.value: round(
                raw_prob_map.get(LeakClass.MODERATE_LEAK.value, 0.0), 4
            ),
            LeakClass.CRITICAL_LEAK.value: round(
                raw_prob_map.get(LeakClass.CRITICAL_LEAK.value, 0.0), 4
            ),
        }

        # Re-normalize tiny rounding drift so probabilities sum cleanly to ~1.0
        total_p = sum(public_probs.values())
        if total_p > 0.0:
            public_probs = {k: round(v / total_p, 4) for k, v in public_probs.items()}

        predicted_label = max(public_probs, key=lambda k: public_probs[k])
        confidence = float(public_probs[predicted_label])

        return MLPredictionResult(
            predicted_leak_class=LeakClass(predicted_label),
            class_probabilities=public_probs,
            anomaly_score=round(anomaly_score, 4),
            transient_spike_detected=transient_spike,
            confidence=round(confidence, 4),
        )
