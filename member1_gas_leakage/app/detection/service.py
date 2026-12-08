"""End-to-end orchestration service for Member 1 leakage analysis."""

from datetime import UTC, datetime

from app.config import Settings
from app.detection.fusion import fuse_detections
from app.detection.ml_inference import LeakageMLPredictor
from app.detection.rules import evaluate_safety_rules
from app.preprocessing.features import extract_window_features
from app.preprocessing.validator import preprocess_telemetry
from app.schemas.assessment import TelemetryAnalysisResponse, TelemetrySummary
from app.schemas.telemetry import TelemetryAnalysisRequest


class LeakageDetectionService:
    """Stateless inference service coordinating validation, features, rules, ML, and fusion."""

    def __init__(self, settings: Settings, predictor: LeakageMLPredictor) -> None:
        self.settings = settings
        self.predictor = predictor

    def analyze(self, request: TelemetryAnalysisRequest) -> TelemetryAnalysisResponse:
        """Analyze a telemetry batch and return a standardized LeakageAssessment."""
        preprocessed = preprocess_telemetry(
            readings=request.readings,
            ventilation_level=request.sensor_metadata.ventilation_level,
            expected_interval_sec=request.sensor_metadata.sampling_interval_sec,
            settings=self.settings,
        )

        features = extract_window_features(
            preprocessed=preprocessed,
            settings=self.settings,
        )

        rules_result = evaluate_safety_rules(
            preprocessed=preprocessed,
            features=features,
            data_source_type=request.data_source_type,
            sensor_metadata=request.sensor_metadata,
            settings=self.settings,
        )

        ml_result = None
        if not rules_result.is_sensor_fault and not rules_result.is_insufficient_data:
            ml_result = self.predictor.predict(features.feature_vector)

        assessment, diagnostics = fuse_detections(
            rules_result=rules_result,
            ml_result=ml_result,
            features=features,
            settings=self.settings,
        )

        if preprocessed.valid_ppm_count > 0:
            latest_ppm = round(features.short.current_ppm, 2)
            max_ppm = round(features.medium.max_ppm, 2)
            mean_ppm = round(features.medium.mean_ppm, 2)
            slope = round(features.short.slope_ppm_per_sec, 4)
        else:
            latest_ppm = None
            max_ppm = None
            mean_ppm = None
            slope = 0.0

        summary = TelemetrySummary(
            window_start=preprocessed.timestamps[0],
            window_end=preprocessed.timestamps[-1],
            sample_count=preprocessed.sample_count,
            latest_lpg_ppm=latest_ppm,
            max_lpg_ppm=max_ppm,
            mean_lpg_ppm=mean_ppm,
            rate_of_change_ppm_per_sec=slope,
        )

        return TelemetryAnalysisResponse(
            request_id=request.request_id,
            cylinder_id=request.cylinder_id,
            assessed_at=datetime.now(UTC),
            data_source_type=request.data_source_type,
            model_version=self.predictor.model_version,
            assessment=assessment,
            telemetry_summary=summary,
            diagnostics=diagnostics,
        )
