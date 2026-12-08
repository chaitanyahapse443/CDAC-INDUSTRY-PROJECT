"""Tests for deterministic safety rules, critical severity overrides, and fusion."""

from app.config import Settings
from app.detection.fusion import fuse_detections
from app.detection.ml_inference import MLPredictionResult
from app.detection.rules import evaluate_safety_rules
from app.preprocessing.features import extract_window_features
from app.preprocessing.validator import preprocess_telemetry
from app.schemas.common import (
    DataSourceType,
    DetectionSource,
    LeakClass,
    RecommendedAction,
    RiskLevel,
    SensorHealthStatus,
    VentilationLevel,
)
from app.schemas.telemetry import SensorMetadata
from tests.conftest import make_readings


def _run_rules_and_fusion(
    ppm_values: list[float | None],
    settings: Settings,
    mock_ml: MLPredictionResult | None = None,
    data_source_type: DataSourceType = DataSourceType.SIMULATED,
    calibrated: bool = False,
):
    readings = make_readings(ppm_values, interval_sec=5.0)
    metadata = SensorMetadata(
        sensor_id="TEST-01",
        sensor_model="MQ-6_EQUIVALENT",
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.MEDIUM,
        calibrated=calibrated,
    )
    pre = preprocess_telemetry(
        readings=readings,
        ventilation_level=metadata.ventilation_level,
        expected_interval_sec=metadata.sampling_interval_sec,
        settings=settings,
    )
    feats = extract_window_features(pre, settings)
    rules = evaluate_safety_rules(pre, feats, data_source_type, metadata, settings)
    assessment, diagnostics = fuse_detections(rules, mock_ml, feats, settings)
    return rules, assessment, diagnostics


def test_critical_rule_cannot_be_downgraded_by_ml(test_settings: Settings) -> None:
    """Even if ML erroneously predicts NO_LEAK, critical threshold enforces CRITICAL."""
    fake_safe_ml = MLPredictionResult(
        predicted_leak_class=LeakClass.NO_LEAK,
        class_probabilities={
            "NO_LEAK": 0.99,
            "SLOW_LEAK": 0.01,
            "MODERATE_LEAK": 0.0,
            "CRITICAL_LEAK": 0.0,
        },
        anomaly_score=0.05,
        transient_spike_detected=False,
        confidence=0.99,
    )
    _, assessment, diagnostics = _run_rules_and_fusion(
        [100.0, 600.0, 1400.0, 2800.0, 3500.0],
        settings=test_settings,
        mock_ml=fake_safe_ml,
    )
    assert assessment.leak_detected is True
    assert assessment.leak_class == LeakClass.CRITICAL_LEAK
    assert assessment.risk_level == RiskLevel.CRITICAL
    assert assessment.risk_score >= 88.0
    assert diagnostics.detection_source == DetectionSource.SAFETY_OVERRIDE
    assert "CRITICAL_CONCENTRATION_THRESHOLD" in diagnostics.triggered_rules


def test_flatline_sensor_fault_never_marked_safe(test_settings: Settings) -> None:
    """Constant identical readings trigger SENSOR_FLATLINE and HIGH risk."""
    _, assessment, diagnostics = _run_rules_and_fusion(
        [35.0, 35.0, 35.0, 35.0, 35.0, 35.0],
        settings=test_settings,
    )
    assert assessment.leak_class == LeakClass.SENSOR_FAULT
    assert assessment.sensor_health_status == SensorHealthStatus.FAULTY
    assert assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert assessment.recommended_action == RecommendedAction.CHECK_SENSOR_HARDWARE
    assert "SENSOR_FLATLINE" in diagnostics.triggered_rules


def test_saturated_sensor_triggers_critical_fault(test_settings: Settings) -> None:
    """Saturated readings escalate to CRITICAL risk rather than silent safety."""
    _, assessment, diagnostics = _run_rules_and_fusion(
        [40.0, 50.0, 22500.0, 22500.0, 22500.0],
        settings=test_settings,
    )
    assert assessment.leak_class == LeakClass.SENSOR_FAULT
    assert assessment.risk_level == RiskLevel.CRITICAL
    assert assessment.sensor_health_status == SensorHealthStatus.FAULTY
    assert "SENSOR_SATURATION" in diagnostics.triggered_rules


def test_insufficient_samples_never_reported_low_safe(test_settings: Settings) -> None:
    """Fewer than minimum samples marks INSUFFICIENT_DATA and at least MODERATE risk."""
    _, assessment, _ = _run_rules_and_fusion([24.0, 25.0], settings=test_settings)
    assert assessment.sensor_health_status == SensorHealthStatus.INSUFFICIENT_DATA
    assert assessment.risk_level != RiskLevel.LOW
    assert assessment.recommended_action == RecommendedAction.COLLECT_MORE_SAMPLES_AND_VERIFY_SENSOR


def test_uncalibrated_hardware_sensor_flagged(test_settings: Settings) -> None:
    """Uncalibrated HARDWARE telemetry cannot return unguarded normal status."""
    fake_normal_ml = MLPredictionResult(
        predicted_leak_class=LeakClass.NO_LEAK,
        class_probabilities={
            "NO_LEAK": 0.96,
            "SLOW_LEAK": 0.04,
            "MODERATE_LEAK": 0.0,
            "CRITICAL_LEAK": 0.0,
        },
        anomaly_score=0.1,
        transient_spike_detected=False,
        confidence=0.96,
    )
    _, assessment, diagnostics = _run_rules_and_fusion(
        [22.0, 25.0, 21.0, 24.0, 26.0],
        settings=test_settings,
        mock_ml=fake_normal_ml,
        data_source_type=DataSourceType.HARDWARE,
        calibrated=False,
    )
    assert "UNCALIBRATED_HARDWARE_SENSOR" in diagnostics.triggered_rules
    assert assessment.sensor_health_status == SensorHealthStatus.DEGRADED
    assert assessment.recommended_action == RecommendedAction.CALIBRATE_HARDWARE_SENSOR
