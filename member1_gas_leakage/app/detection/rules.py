"""Deterministic safety rules engine for LPG leakage and sensor health guardrails.

IMPORTANT CALIBRATION NOTICE:
All concentration and rate-of-change thresholds used by these rules are
configurable software simulation / uncalibrated reference defaults. They do NOT
represent certified physical safety limits for any specific gas detector hardware.
Real-world deployment requires hardware sensor calibration and compliance
validation.
"""

from dataclasses import dataclass

from app.config import Settings
from app.preprocessing.features import ExtractedFeatures
from app.preprocessing.validator import PreprocessedTelemetry
from app.schemas.common import (
    DataSourceType,
    LeakClass,
    RiskLevel,
    SensorHealthStatus,
)
from app.schemas.telemetry import SensorMetadata

RISK_ORDER: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MODERATE: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}

LEAK_CLASS_ORDER: dict[LeakClass, int] = {
    LeakClass.NO_LEAK: 0,
    LeakClass.SLOW_LEAK: 1,
    LeakClass.MODERATE_LEAK: 2,
    LeakClass.CRITICAL_LEAK: 3,
    LeakClass.SENSOR_FAULT: 4,
}


@dataclass(frozen=True)
class RuleEvaluationResult:
    """Output of deterministic safety and sensor-health rules."""

    triggered_rules: list[str]
    reasons: list[str]
    min_risk_level: RiskLevel
    min_leak_class: LeakClass
    sensor_health_status: SensorHealthStatus
    is_sensor_fault: bool
    is_saturated: bool
    is_insufficient_data: bool
    is_uncalibrated_hardware: bool
    critical_override: bool


def _max_risk(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if RISK_ORDER[a] >= RISK_ORDER[b] else b


def _max_leak_class(a: LeakClass, b: LeakClass) -> LeakClass:
    return a if LEAK_CLASS_ORDER[a] >= LEAK_CLASS_ORDER[b] else b


def evaluate_safety_rules(
    preprocessed: PreprocessedTelemetry,
    features: ExtractedFeatures,
    data_source_type: DataSourceType,
    sensor_metadata: SensorMetadata,
    settings: Settings,
) -> RuleEvaluationResult:
    """Evaluate hard safety guardrails and sensor integrity checks."""
    triggered: list[str] = []
    reasons: list[str] = []
    min_risk = RiskLevel.LOW
    min_leak = LeakClass.NO_LEAK
    health_status = SensorHealthStatus.OK
    is_fault = False
    is_saturated = False
    is_insufficient = False
    is_uncalibrated_hw = False
    critical_override = False

    # 1. Sensor Fault & Integrity Checks
    if preprocessed.valid_ppm_count == 0:
        triggered.append("SENSOR_ALL_INVALID_OR_MISSING")
        reasons.append("No valid LPG ppm readings in telemetry window; sensor stream unreliable.")
        is_fault = True
        health_status = SensorHealthStatus.FAULTY
        min_risk = _max_risk(min_risk, RiskLevel.HIGH)

    if preprocessed.saturated_ppm_count > 0:
        triggered.append("SENSOR_SATURATION")
        reasons.append(
            f"Sensor reading reached saturation ceiling (>= {settings.saturation_ppm:.0f} ppm); "
            "indicates either extreme gas concentration or hardware saturation fault."
        )
        is_fault = True
        is_saturated = True
        health_status = SensorHealthStatus.FAULTY
        min_risk = _max_risk(min_risk, RiskLevel.CRITICAL)
        critical_override = True

    if preprocessed.negative_ppm_count > 0 or preprocessed.out_of_range_ppm_count > 0:
        triggered.append("SENSOR_OUT_OF_RANGE_OR_NEGATIVE")
        reasons.append(
            f"Detected {preprocessed.out_of_range_ppm_count} out-of-range/negative LPG readings."
        )
        is_fault = True
        health_status = SensorHealthStatus.FAULTY
        min_risk = _max_risk(min_risk, RiskLevel.HIGH)

    if (
        preprocessed.valid_ppm_count > 0
        and preprocessed.missing_or_invalid_ratio > settings.max_invalid_ratio
    ):
        triggered.append("SENSOR_HIGH_MISSING_RATIO")
        reasons.append(
            f"Missing/invalid sample ratio ({preprocessed.missing_or_invalid_ratio:.2f}) "
            f"exceeds allowed limit ({settings.max_invalid_ratio:.2f})."
        )
        is_fault = True
        health_status = SensorHealthStatus.FAULTY
        min_risk = _max_risk(min_risk, RiskLevel.HIGH)

    if (
        features.medium.valid_count >= settings.min_flatline_samples
        and features.medium.rolling_std < settings.flatline_std_epsilon
    ):
        triggered.append("SENSOR_FLATLINE")
        reasons.append(
            f"Sensor variance collapsed (std={features.medium.rolling_std:.4f} ppm over "
            f"{features.medium.valid_count} samples); possible stuck or disconnected sensor."
        )
        is_fault = True
        health_status = SensorHealthStatus.FAULTY
        min_risk = _max_risk(min_risk, RiskLevel.HIGH)

    if preprocessed.env_invalid_count > 0 and not is_fault:
        triggered.append("ENV_COVARIATE_OUT_OF_RANGE")
        reasons.append("Temperature or humidity readings contain invalid/out-of-range values.")
        health_status = SensorHealthStatus.DEGRADED
        min_risk = _max_risk(min_risk, RiskLevel.MODERATE)

    # 2. Sample Sufficiency Check
    if preprocessed.sample_count < settings.min_samples_for_analysis:
        triggered.append("INSUFFICIENT_TELEMETRY_SAMPLES")
        reasons.append(
            f"Received {preprocessed.sample_count} samples; minimum "
            f"{settings.min_samples_for_analysis} required for reliable trend analysis."
        )
        is_insufficient = True
        if health_status == SensorHealthStatus.OK:
            health_status = SensorHealthStatus.INSUFFICIENT_DATA
        min_risk = _max_risk(min_risk, RiskLevel.MODERATE)

    # 3. Hardware Calibration Provenance Check
    if data_source_type == DataSourceType.HARDWARE and not sensor_metadata.calibrated:
        triggered.append("UNCALIBRATED_HARDWARE_SENSOR")
        reasons.append(
            "Physical hardware telemetry is marked uncalibrated; thresholds are advisory only."
        )
        is_uncalibrated_hw = True
        if health_status == SensorHealthStatus.OK:
            health_status = SensorHealthStatus.DEGRADED
        min_risk = _max_risk(min_risk, RiskLevel.MODERATE)

    # 4. Concentration & Rate-of-Change Guardrails (skip if no valid ppm at all)
    if preprocessed.valid_ppm_count > 0 and not is_saturated:
        cur_ppm = features.short.current_ppm
        max_ppm = features.short.max_ppm
        short_slope = features.short.slope_ppm_per_sec
        med_slope = features.medium.slope_ppm_per_sec

        if max_ppm >= settings.critical_ppm_threshold or cur_ppm >= settings.critical_ppm_threshold:
            triggered.append("CRITICAL_CONCENTRATION_THRESHOLD")
            reasons.append(
                f"LPG concentration ({max_ppm:.1f} ppm) exceeded critical reference threshold "
                f"({settings.critical_ppm_threshold:.1f} ppm)."
            )
            min_risk = _max_risk(min_risk, RiskLevel.CRITICAL)
            min_leak = _max_leak_class(min_leak, LeakClass.CRITICAL_LEAK)
            critical_override = True

        elif max_ppm >= settings.high_ppm_threshold or cur_ppm >= settings.high_ppm_threshold:
            triggered.append("HIGH_CONCENTRATION_THRESHOLD")
            reasons.append(
                f"LPG concentration ({cur_ppm:.1f} ppm) exceeded high reference threshold "
                f"({settings.high_ppm_threshold:.1f} ppm)."
            )
            min_risk = _max_risk(min_risk, RiskLevel.HIGH)
            min_leak = _max_leak_class(min_leak, LeakClass.MODERATE_LEAK)
            critical_override = True

        elif (
            cur_ppm >= settings.elevated_warning_ppm
            and features.short.fraction_above_early_warning >= 0.5
            and features.short.recent_slope_ppm_per_sec >= -0.5
        ):
            triggered.append("ELEVATED_PERSISTENT_CONCENTRATION")
            reasons.append(
                f"Sustained elevated LPG concentration ({cur_ppm:.1f} ppm >= "
                f"{settings.elevated_warning_ppm:.1f} ppm)."
            )
            min_risk = _max_risk(min_risk, RiskLevel.MODERATE)
            min_leak = _max_leak_class(min_leak, LeakClass.SLOW_LEAK)

        if (
            features.short.sample_count >= 4
            and short_slope >= settings.rapid_rise_slope_ppm_per_sec
            and features.short.consecutive_elevated_rising_samples >= 3
            and cur_ppm >= max_ppm * 0.90
            and (
                cur_ppm >= settings.elevated_warning_ppm
                or short_slope >= 2.0 * settings.rapid_rise_slope_ppm_per_sec
            )
            and features.short.baseline_delta_ppm > 40.0
        ):
            triggered.append("RAPID_CONCENTRATION_RISE")
            reasons.append(
                f"Rapid concentration surge detected (+{short_slope:.2f} ppm/sec)."
            )
            if short_slope >= 2.0 * settings.rapid_rise_slope_ppm_per_sec:
                min_risk = _max_risk(min_risk, RiskLevel.CRITICAL)
                min_leak = _max_leak_class(min_leak, LeakClass.CRITICAL_LEAK)
            else:
                min_risk = _max_risk(min_risk, RiskLevel.HIGH)
                min_leak = _max_leak_class(min_leak, LeakClass.MODERATE_LEAK)
            critical_override = True

        if (
            features.medium.sample_count >= settings.min_consecutive_rising_samples
            and med_slope >= settings.sustained_rise_slope_ppm_per_sec
            and (
                features.medium.consecutive_elevated_rising_samples
                >= settings.min_consecutive_rising_samples
            )
            and features.medium.baseline_delta_ppm > 25.0
            and features.short.recent_slope_ppm_per_sec > 0.0
        ):
            triggered.append("SUSTAINED_POSITIVE_GRADIENT")
            reasons.append(
                f"Sustained rising LPG concentration (+{med_slope:.2f} ppm/sec over "
                f"{features.medium.consecutive_elevated_rising_samples} consecutive steps)."
            )
            min_risk = _max_risk(min_risk, RiskLevel.MODERATE)
            min_leak = _max_leak_class(min_leak, LeakClass.SLOW_LEAK)

    if is_fault:
        min_leak = LeakClass.SENSOR_FAULT

    return RuleEvaluationResult(
        triggered_rules=triggered,
        reasons=reasons,
        min_risk_level=min_risk,
        min_leak_class=min_leak,
        sensor_health_status=health_status,
        is_sensor_fault=is_fault,
        is_saturated=is_saturated,
        is_insufficient_data=is_insufficient,
        is_uncalibrated_hardware=is_uncalibrated_hw,
        critical_override=critical_override,
    )
