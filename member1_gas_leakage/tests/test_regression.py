"""Regression tests for transient spikes, persistence, recovery, and critical overrides."""

from app.config import Settings
from app.detection.fusion import fuse_detections
from app.detection.ml_inference import LeakageMLPredictor, MLPredictionResult
from app.detection.rules import evaluate_safety_rules
from app.detection.service import LeakageDetectionService
from app.preprocessing.features import extract_window_features
from app.preprocessing.validator import preprocess_telemetry
from app.schemas.common import (
    DataSourceType,
    DetectionSource,
    LeakClass,
    RiskLevel,
    SensorFaultType,
    SensorHealthStatus,
    SimulationScenario,
    VentilationLevel,
)
from app.schemas.telemetry import SensorMetadata, TelemetryAnalysisRequest, TelemetryReading
from app.simulator.generator import GasSensorSimulator
from tests.conftest import make_readings


def _build_service(settings: Settings) -> LeakageDetectionService:
    predictor = LeakageMLPredictor(
        bundle_path=settings.model_bundle_path,
        metadata_path=settings.model_metadata_path,
    )
    return LeakageDetectionService(settings=settings, predictor=predictor)


def test_regression_ambient_spike_returns_to_baseline_without_false_alarm(
    test_settings: Settings,
) -> None:
    """Ambient spike rising briefly and decaying to baseline produces zero false alarms."""
    service = _build_service(test_settings)
    sim_readings = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.AMBIENT_SPIKE,
        duration_sec=240,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.MEDIUM,
        leak_onset_sec=40,
        random_seed=303,
    )
    telemetry = [
        TelemetryReading(
            timestamp=r.timestamp,
            lpg_ppm=r.lpg_ppm,
            temperature_c=r.temperature_c,
            humidity_pct=r.humidity_pct,
        )
        for r in sim_readings
    ]

    false_alarm_frames = 0
    for end_i in range(test_settings.min_samples_for_analysis, len(telemetry) + 1):
        req = TelemetryAnalysisRequest(
            request_id=f"reg-spike-{end_i}",
            cylinder_id="CYL-REG-SPIKE",
            data_source_type=DataSourceType.SIMULATED,
            sensor_metadata=SensorMetadata(
                sensor_id="SIM-REG-01",
                sampling_interval_sec=5.0,
                ventilation_level=VentilationLevel.MEDIUM,
            ),
            readings=telemetry[max(0, end_i - 37) : end_i],
        )
        resp = service.analyze(req)
        if resp.assessment.leak_detected:
            false_alarm_frames += 1

    assert false_alarm_frames == 0
    assert resp.assessment.leak_class == LeakClass.NO_LEAK
    assert resp.assessment.risk_level == RiskLevel.LOW


def test_regression_recovery_after_transient_spike_window(test_settings: Settings) -> None:
    """A window showing a sharp peak followed by active decay recovers cleanly to NO_LEAK."""
    # Peaked at 310 ppm, actively decaying down to 145 ppm
    ppm_series = [24.0, 25.0, 95.0, 230.0, 310.0, 260.0, 205.0, 145.0]
    readings = make_readings(ppm_series, interval_sec=5.0)
    metadata = SensorMetadata(
        sensor_id="REG-REC-01",
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.MEDIUM,
    )
    pre = preprocess_telemetry(
        readings=readings,
        ventilation_level=metadata.ventilation_level,
        expected_interval_sec=5.0,
        settings=test_settings,
    )
    feats = extract_window_features(pre, test_settings)
    rules = evaluate_safety_rules(pre, feats, DataSourceType.SIMULATED, metadata, test_settings)

    # Simulate ML classifier leaning SLOW_LEAK during late decay
    ml_pred = MLPredictionResult(
        predicted_leak_class=LeakClass.SLOW_LEAK,
        class_probabilities={
            "NO_LEAK": 0.35,
            "SLOW_LEAK": 0.55,
            "MODERATE_LEAK": 0.10,
            "CRITICAL_LEAK": 0.0,
        },
        anomaly_score=0.72,
        transient_spike_detected=True,
        confidence=0.55,
    )
    assessment, diagnostics = fuse_detections(rules, ml_pred, feats, test_settings)
    assert assessment.leak_detected is False
    assert assessment.leak_class == LeakClass.NO_LEAK
    assert assessment.risk_level == RiskLevel.LOW
    assert diagnostics.transient_spike_detected is True


def test_regression_warning_persistence_configurable(test_settings: Settings) -> None:
    """Non-critical warnings respect configurable persistence without delaying sustained leaks."""
    # Only 2 rising samples at the end (< default persistence=4)
    brief_ppm = [24.0, 25.0, 26.0, 25.0, 75.0, 130.0]
    brief_readings = make_readings(brief_ppm, interval_sec=5.0)
    metadata = SensorMetadata(
        sensor_id="REG-PERSIST-01",
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.MEDIUM,
    )

    pre = preprocess_telemetry(brief_readings, VentilationLevel.MEDIUM, 5.0, test_settings)
    feats = extract_window_features(pre, test_settings)
    rules = evaluate_safety_rules(pre, feats, DataSourceType.SIMULATED, metadata, test_settings)
    ml_slow = MLPredictionResult(
        predicted_leak_class=LeakClass.SLOW_LEAK,
        class_probabilities={
            "NO_LEAK": 0.25,
            "SLOW_LEAK": 0.65,
            "MODERATE_LEAK": 0.10,
            "CRITICAL_LEAK": 0.0,
        },
        anomaly_score=0.65,
        transient_spike_detected=False,
        confidence=0.65,
    )

    # With persistence=4, 2 rising samples below high threshold are held
    held_assessment, _ = fuse_detections(rules, ml_slow, feats, test_settings)
    assert held_assessment.leak_detected is False

    # With persistence=1, the same input triggers immediately
    immediate_settings = test_settings.model_copy(
        update={"non_critical_warning_persistence_samples": 1}
    )
    imm_assessment, _ = fuse_detections(rules, ml_slow, feats, immediate_settings)
    assert imm_assessment.leak_detected is True
    assert imm_assessment.leak_class == LeakClass.SLOW_LEAK

    # With 4 rising samples, persistence=4 confirms the sustained leak
    sustained_readings = make_readings([25.0, 48.0, 78.0, 112.0, 148.0], interval_sec=5.0)
    pre_sus = preprocess_telemetry(sustained_readings, VentilationLevel.MEDIUM, 5.0, test_settings)
    feats_sus = extract_window_features(pre_sus, test_settings)
    rules_sus = evaluate_safety_rules(
        pre_sus, feats_sus, DataSourceType.SIMULATED, metadata, test_settings
    )
    sus_assessment, _ = fuse_detections(rules_sus, ml_slow, feats_sus, test_settings)
    assert sus_assessment.leak_detected is True
    assert sus_assessment.leak_class == LeakClass.SLOW_LEAK


def test_regression_sustained_slow_leak_detected(test_settings: Settings) -> None:
    """Sustained slow leak episode must be reliably detected without missing."""
    service = _build_service(test_settings)
    sim_readings = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.SLOW_LEAK,
        duration_sec=240,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.LOW,
        leak_onset_sec=30,
        random_seed=404,
    )
    telemetry = [
        TelemetryReading(
            timestamp=r.timestamp,
            lpg_ppm=r.lpg_ppm,
            temperature_c=r.temperature_c,
            humidity_pct=r.humidity_pct,
        )
        for r in sim_readings
    ]
    req = TelemetryAnalysisRequest(
        request_id="reg-slow-leak",
        cylinder_id="CYL-REG-SLOW",
        data_source_type=DataSourceType.SIMULATED,
        sensor_metadata=SensorMetadata(
            sensor_id="SIM-REG-02",
            sampling_interval_sec=5.0,
            ventilation_level=VentilationLevel.LOW,
        ),
        readings=telemetry[-25:],
    )
    resp = service.analyze(req)
    assert resp.assessment.leak_detected is True
    assert resp.assessment.leak_class in (LeakClass.SLOW_LEAK, LeakClass.MODERATE_LEAK)
    assert resp.assessment.risk_level in (RiskLevel.MODERATE, RiskLevel.HIGH)


def test_regression_sudden_critical_leak_immediate_no_persistence_delay(
    test_settings: Settings,
) -> None:
    """Sudden critical concentration must bypass persistence and alert CRITICAL immediately."""
    service = _build_service(test_settings)
    # Single sudden jump past critical threshold even with normal prior samples
    readings = make_readings([25.0, 26.0, 24.0, 3200.0], interval_sec=5.0)
    req = TelemetryAnalysisRequest(
        request_id="reg-crit-imm",
        cylinder_id="CYL-REG-CRIT",
        data_source_type=DataSourceType.SIMULATED,
        sensor_metadata=SensorMetadata(
            sensor_id="SIM-REG-03",
            sampling_interval_sec=5.0,
            ventilation_level=VentilationLevel.MEDIUM,
        ),
        readings=readings,
    )
    resp = service.analyze(req)
    assert resp.assessment.leak_detected is True
    assert resp.assessment.leak_class == LeakClass.CRITICAL_LEAK
    assert resp.assessment.risk_level == RiskLevel.CRITICAL
    assert "CRITICAL_CONCENTRATION_THRESHOLD" in resp.diagnostics.triggered_rules


def test_regression_critical_override_despite_ml_no_leak(test_settings: Settings) -> None:
    """Critical safety rules cannot be downgraded even if ML predicts NO_LEAK with p=0.99."""
    readings = make_readings([30.0, 45.0, 900.0, 2900.0], interval_sec=5.0)
    metadata = SensorMetadata(
        sensor_id="REG-OVR-01",
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.MEDIUM,
    )
    pre = preprocess_telemetry(readings, VentilationLevel.MEDIUM, 5.0, test_settings)
    feats = extract_window_features(pre, test_settings)
    rules = evaluate_safety_rules(pre, feats, DataSourceType.SIMULATED, metadata, test_settings)

    ml_no_leak = MLPredictionResult(
        predicted_leak_class=LeakClass.NO_LEAK,
        class_probabilities={
            "NO_LEAK": 0.99,
            "SLOW_LEAK": 0.01,
            "MODERATE_LEAK": 0.0,
            "CRITICAL_LEAK": 0.0,
        },
        anomaly_score=0.02,
        transient_spike_detected=False,
        confidence=0.99,
    )
    assessment, diagnostics = fuse_detections(rules, ml_no_leak, feats, test_settings)
    assert assessment.leak_detected is True
    assert assessment.leak_class == LeakClass.CRITICAL_LEAK
    assert assessment.risk_level == RiskLevel.CRITICAL
    assert diagnostics.detection_source == DetectionSource.SAFETY_OVERRIDE


def test_regression_sensor_faults_never_safe(test_settings: Settings) -> None:
    """All simulated sensor fault modes must produce SENSOR_FAULT and non-LOW risk."""
    service = _build_service(test_settings)
    for fault_type in SensorFaultType:
        sim_readings = GasSensorSimulator.generate_episode(
            scenario=SimulationScenario.SENSOR_FAULT,
            duration_sec=90,
            sampling_interval_sec=5.0,
            leak_onset_sec=20,
            fault_type=fault_type,
            random_seed=91,
        )
        telemetry = [
            TelemetryReading(
                timestamp=r.timestamp,
                lpg_ppm=r.lpg_ppm,
                temperature_c=r.temperature_c,
                humidity_pct=r.humidity_pct,
            )
            for r in sim_readings
        ]
        req = TelemetryAnalysisRequest(
            request_id=f"reg-fault-{fault_type.value}",
            cylinder_id="CYL-REG-FAULT",
            data_source_type=DataSourceType.HARDWARE,
            sensor_metadata=SensorMetadata(
                sensor_id="HW-REG-01",
                sampling_interval_sec=5.0,
                ventilation_level=VentilationLevel.MEDIUM,
                calibrated=True,
            ),
            readings=telemetry[-12:],
        )
        resp = service.analyze(req)
        assert resp.assessment.leak_class == LeakClass.SENSOR_FAULT
        assert resp.assessment.sensor_health_status == SensorHealthStatus.FAULTY
        assert resp.assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)


def test_regression_adaptive_persistence_gentle_vs_sharp_surge(test_settings: Settings) -> None:
    """Gentle slow leaks confirm at base persistence=3; sharp sub-500 surges require 4 steps."""
    metadata = SensorMetadata(
        sensor_id="REG-ADAPT-01",
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.MEDIUM,
    )
    ml_slow = MLPredictionResult(
        predicted_leak_class=LeakClass.SLOW_LEAK,
        class_probabilities={
            "NO_LEAK": 0.20,
            "SLOW_LEAK": 0.70,
            "MODERATE_LEAK": 0.10,
            "CRITICAL_LEAK": 0.0,
        },
        anomaly_score=0.72,
        transient_spike_detected=False,
        confidence=0.70,
    )
    ml_mod = MLPredictionResult(
        predicted_leak_class=LeakClass.MODERATE_LEAK,
        class_probabilities={
            "NO_LEAK": 0.15,
            "SLOW_LEAK": 0.15,
            "MODERATE_LEAK": 0.70,
            "CRITICAL_LEAK": 0.0,
        },
        anomaly_score=0.80,
        transient_spike_detected=False,
        confidence=0.70,
    )

    # 1. Gentle slow leak with 3 elevated rising steps (slope ~ 4.2 ppm/s < 8.0) -> CONFIRMED
    gentle_readings = make_readings([25.0, 24.0, 26.0, 48.0, 70.0, 92.0], interval_sec=5.0)
    pre_g = preprocess_telemetry(gentle_readings, VentilationLevel.MEDIUM, 5.0, test_settings)
    feats_g = extract_window_features(pre_g, test_settings)
    rules_g = evaluate_safety_rules(
        pre_g, feats_g, DataSourceType.SIMULATED, metadata, test_settings
    )
    assert feats_g.short.consecutive_elevated_rising_samples == 3
    g_assessment, _ = fuse_detections(rules_g, ml_slow, feats_g, test_settings)
    assert g_assessment.leak_detected is True
    assert g_assessment.leak_class == LeakClass.SLOW_LEAK

    # 2. Sharp sub-500 ppm surge with 3 elevated rising steps (slope >= 8.0) -> HELD by surge guard
    sharp_3_readings = make_readings([24.0, 25.0, 23.0, 95.0, 185.0, 280.0], interval_sec=5.0)
    pre_s3 = preprocess_telemetry(sharp_3_readings, VentilationLevel.MEDIUM, 5.0, test_settings)
    feats_s3 = extract_window_features(pre_s3, test_settings)
    rules_s3 = evaluate_safety_rules(
        pre_s3, feats_s3, DataSourceType.SIMULATED, metadata, test_settings
    )
    assert feats_s3.short.consecutive_elevated_rising_samples == 3
    s3_assessment, _ = fuse_detections(rules_s3, ml_mod, feats_s3, test_settings)
    assert s3_assessment.leak_detected is False

    # 3. Sharp surge persisting to 4 elevated rising steps -> CONFIRMED
    sharp_4_readings = make_readings([24.0, 23.0, 95.0, 185.0, 280.0, 375.0], interval_sec=5.0)
    pre_s4 = preprocess_telemetry(sharp_4_readings, VentilationLevel.MEDIUM, 5.0, test_settings)
    feats_s4 = extract_window_features(pre_s4, test_settings)
    rules_s4 = evaluate_safety_rules(
        pre_s4, feats_s4, DataSourceType.SIMULATED, metadata, test_settings
    )
    assert feats_s4.short.consecutive_elevated_rising_samples == 4
    s4_assessment, _ = fuse_detections(rules_s4, ml_mod, feats_s4, test_settings)
    assert s4_assessment.leak_detected is True


def test_regression_baseline_noise_jitter_does_not_inflate_elevated_count(
    test_settings: Settings,
) -> None:
    """Pre-spike baseline noise must not inflate consecutive elevated rising steps."""
    service = _build_service(test_settings)
    # 3 baseline noise rises (17 -> 19 -> 24 -> 28) followed by 2 spike jumps
    readings = make_readings(
        [20.24, 17.22, 19.25, 24.49, 28.32, 158.7, 270.26],
        interval_sec=5.0,
    )
    pre = preprocess_telemetry(readings, VentilationLevel.LOW, 5.0, test_settings)
    feats = extract_window_features(pre, test_settings)
    assert feats.short.consecutive_elevated_rising_samples == 2

    req = TelemetryAnalysisRequest(
        request_id="reg-noise-jitter",
        cylinder_id="CYL-NOISE",
        data_source_type=DataSourceType.SIMULATED,
        sensor_metadata=SensorMetadata(
            sensor_id="SIM-NOISE-01",
            sampling_interval_sec=5.0,
            ventilation_level=VentilationLevel.LOW,
        ),
        readings=readings,
    )
    resp = service.analyze(req)
    assert "SUSTAINED_POSITIVE_GRADIENT" not in resp.diagnostics.triggered_rules
    assert resp.assessment.leak_detected is False

