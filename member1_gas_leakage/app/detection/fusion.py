"""Conservative decision-fusion and risk-scoring layer for Member 1."""

from app.config import Settings
from app.detection.ml_inference import PUBLIC_LEAK_CLASSES, MLPredictionResult
from app.detection.rules import LEAK_CLASS_ORDER, RISK_ORDER, RuleEvaluationResult
from app.preprocessing.features import ExtractedFeatures
from app.schemas.assessment import AssessmentResult, DiagnosticsResult
from app.schemas.common import (
    DetectionSource,
    LeakClass,
    RecommendedAction,
    RiskLevel,
)

LEAK_CLASS_TO_RISK: dict[LeakClass, RiskLevel] = {
    LeakClass.NO_LEAK: RiskLevel.LOW,
    LeakClass.SLOW_LEAK: RiskLevel.MODERATE,
    LeakClass.MODERATE_LEAK: RiskLevel.HIGH,
    LeakClass.CRITICAL_LEAK: RiskLevel.CRITICAL,
    LeakClass.SENSOR_FAULT: RiskLevel.HIGH,
}

RISK_TO_ACTION: dict[RiskLevel, RecommendedAction] = {
    RiskLevel.LOW: RecommendedAction.NORMAL_MONITORING,
    RiskLevel.MODERATE: RecommendedAction.INSPECT_VALVE_AND_VENTILATE,
    RiskLevel.HIGH: RecommendedAction.SHUT_OFF_VALVE_AND_VENTILATE,
    RiskLevel.CRITICAL: RecommendedAction.EVACUATE_AND_EMERGENCY_SHUTOFF,
}


def _max_risk(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if RISK_ORDER[a] >= RISK_ORDER[b] else b


def _max_leak_class(a: LeakClass, b: LeakClass) -> LeakClass:
    return a if LEAK_CLASS_ORDER[a] >= LEAK_CLASS_ORDER[b] else b


def _compute_normalized_risk_score(
    risk_level: RiskLevel,
    leak_class: LeakClass,
    features: ExtractedFeatures,
    ml_result: MLPredictionResult | None,
    rules_result: RuleEvaluationResult,
    settings: Settings,
) -> float:
    """Compute a normalized 0-100 risk score for Member 3 CHI integration.

    Note: This is a module-specific normalized score (0-100), not a certified
    physical risk probability.
    """
    if rules_result.is_saturated:
        return 98.0
    if rules_result.is_sensor_fault:
        return 75.0
    if (
        rules_result.is_insufficient_data
        and RISK_ORDER[risk_level] <= RISK_ORDER[RiskLevel.MODERATE]
    ):
        return 40.0

    ppm_ratio = min(features.short.current_ppm / max(settings.critical_ppm_threshold, 1.0), 1.0)
    anomaly_score = ml_result.anomaly_score if ml_result is not None else 0.0
    leak_prob = (
        1.0 - ml_result.class_probabilities.get(LeakClass.NO_LEAK.value, 1.0)
        if ml_result is not None
        else 0.0
    )

    if risk_level == RiskLevel.LOW:
        raw = 5.0 + 10.0 * ppm_ratio + 8.0 * anomaly_score + 5.0 * leak_prob
        return round(min(max(raw, 0.0), 25.0), 2)
    if risk_level == RiskLevel.MODERATE:
        base = 32.0 if leak_class != LeakClass.NO_LEAK else 28.0
        raw = base + 14.0 * max(leak_prob, ppm_ratio) + 10.0 * anomaly_score
        return round(min(max(raw, 28.0), 59.0), 2)
    if risk_level == RiskLevel.HIGH:
        raw = 64.0 + 12.0 * max(leak_prob, ppm_ratio) + 8.0 * anomaly_score
        return round(min(max(raw, 62.0), 85.0), 2)

    # CRITICAL
    raw = 88.0 + 8.0 * ppm_ratio + 4.0 * max(leak_prob, anomaly_score)
    return round(min(max(raw, 88.0), 100.0), 2)


def fuse_detections(
    rules_result: RuleEvaluationResult,
    ml_result: MLPredictionResult | None,
    features: ExtractedFeatures,
    settings: Settings,
) -> tuple[AssessmentResult, DiagnosticsResult]:
    """Combine deterministic safety rules, anomaly score, and classifier output conservatively."""
    reasons = list(rules_result.reasons)
    empty_probs = {cls: 0.0 for cls in PUBLIC_LEAK_CLASSES}

    # 1. Sensor Fault Path — never report faulty sensor as SAFE/LOW
    if rules_result.is_sensor_fault:
        risk_level = _max_risk(rules_result.min_risk_level, RiskLevel.HIGH)
        action = (
            RecommendedAction.EVACUATE_AND_EMERGENCY_SHUTOFF
            if rules_result.is_saturated
            else RecommendedAction.CHECK_SENSOR_HARDWARE
        )
        risk_score = _compute_normalized_risk_score(
            risk_level=risk_level,
            leak_class=LeakClass.SENSOR_FAULT,
            features=features,
            ml_result=ml_result,
            rules_result=rules_result,
            settings=settings,
        )
        assessment = AssessmentResult(
            leak_detected=False,
            leak_class=LeakClass.SENSOR_FAULT,
            risk_level=risk_level,
            risk_score=risk_score,
            confidence=0.95,
            recommended_action=action,
            sensor_health_status=rules_result.sensor_health_status,
        )
        diagnostics = DiagnosticsResult(
            detection_source=DetectionSource.RULES_ONLY,
            triggered_rules=rules_result.triggered_rules,
            ml_class_probabilities=ml_result.class_probabilities if ml_result else empty_probs,
            anomaly_score=ml_result.anomaly_score if ml_result else 1.0,
            transient_spike_detected=ml_result.transient_spike_detected if ml_result else False,
            reasons=reasons,
        )
        return assessment, diagnostics

    # 2. Insufficient Samples Path — can escalate on critical threshold, never claim SAFE
    if rules_result.is_insufficient_data:
        final_leak = rules_result.min_leak_class
        final_risk = _max_risk(rules_result.min_risk_level, RiskLevel.MODERATE)
        leak_detected = final_leak != LeakClass.NO_LEAK
        action = (
            RISK_TO_ACTION[final_risk]
            if leak_detected
            else RecommendedAction.COLLECT_MORE_SAMPLES_AND_VERIFY_SENSOR
        )
        risk_score = _compute_normalized_risk_score(
            risk_level=final_risk,
            leak_class=final_leak,
            features=features,
            ml_result=ml_result,
            rules_result=rules_result,
            settings=settings,
        )
        assessment = AssessmentResult(
            leak_detected=leak_detected,
            leak_class=final_leak,
            risk_level=final_risk,
            risk_score=risk_score,
            confidence=0.50 if not leak_detected else 0.80,
            recommended_action=action,
            sensor_health_status=rules_result.sensor_health_status,
        )
        diagnostics = DiagnosticsResult(
            detection_source=DetectionSource.RULES_ONLY,
            triggered_rules=rules_result.triggered_rules,
            ml_class_probabilities=empty_probs,
            anomaly_score=0.0,
            transient_spike_detected=False,
            reasons=reasons,
        )
        return assessment, diagnostics

    # 3. Healthy / Degraded Stream — Hybrid Fusion (Rules + ML + Anomaly)
    if ml_result is None:
        final_leak = rules_result.min_leak_class
        final_risk = rules_result.min_risk_level
        detection_source = DetectionSource.RULES_ONLY
        confidence = 0.80 if final_leak != LeakClass.NO_LEAK else 0.70
        probs = empty_probs
        anomaly_score = 0.0
        transient_spike = False
        if not reasons:
            reasons.append("Rules-only evaluation: concentration within baseline range.")
    else:
        probs = ml_result.class_probabilities
        anomaly_score = ml_result.anomaly_score
        transient_spike = ml_result.transient_spike_detected

        ml_leak = ml_result.predicted_leak_class
        ml_risk = LEAK_CLASS_TO_RISK[ml_leak]

        # Anomaly detector escalation for novel rising/elevated patterns
        if (
            ml_leak == LeakClass.NO_LEAK
            and not transient_spike
            and anomaly_score >= settings.anomaly_flag_threshold
            and features.short.baseline_delta_ppm > 35.0
            and features.short.recent_slope_ppm_per_sec > 0.25
        ):
            ml_leak = LeakClass.SLOW_LEAK
            ml_risk = _max_risk(ml_risk, RiskLevel.MODERATE)
            reasons.append(
                f"Unsupervised anomaly score ({anomaly_score:.2f}) flagged abnormal gas rise."
            )

        # Transient spike recovery & configurable non-critical persistence
        # Never suppress or delay deterministic safety rule floors or critical overrides.
        persistence_suppressed = False
        recovery_suppressed = False
        effective_req_persist = settings.non_critical_warning_persistence_samples
        if (
            not rules_result.critical_override
            and rules_result.min_leak_class == LeakClass.NO_LEAK
            and ml_leak in (LeakClass.SLOW_LEAK, LeakClass.MODERATE_LEAK)
            and features.short.current_ppm < settings.high_ppm_threshold
        ):
            is_actively_recovering = (
                features.short.drop_from_peak_ppm >= 20.0
                and features.short.peak_recovery_ratio >= settings.spike_recovery_ratio_threshold
                and features.short.recent_slope_ppm_per_sec
                <= settings.spike_recovery_slope_threshold
                and (features.short.min_ppm - features.medium.min_ppm) < 80.0
            )
            is_decaying_spike_pattern = (
                transient_spike
                and features.short.recent_slope_ppm_per_sec <= 0.15
                and features.short.current_ppm < settings.elevated_warning_ppm
                and (features.short.min_ppm - features.medium.min_ppm) < 60.0
            )
            if is_actively_recovering or is_decaying_spike_pattern:
                ml_leak = LeakClass.NO_LEAK
                ml_risk = RiskLevel.LOW
                transient_spike = True
                recovery_suppressed = True
            else:
                # Adaptive persistence:
                # - Gentle steady climbs (recent_slope < rapid_rise) use base persistence
                #   (default 3) to detect genuine slow leaks faster without noise triggers.
                # - Sharp sub-500 ppm surges (recent_slope >= rapid_rise) use higher surge
                #   persistence (default 4) so brief ambient puffs peak and decay first.
                is_sharp_sub_elevated_surge = (
                    settings.adaptive_persistence_enabled
                    and features.short.recent_slope_ppm_per_sec
                    >= settings.rapid_rise_slope_ppm_per_sec
                    and features.short.current_ppm < settings.elevated_warning_ppm
                )
                req_persist = (
                    max(
                        settings.non_critical_warning_persistence_samples,
                        settings.spike_surge_persistence_samples,
                    )
                    if is_sharp_sub_elevated_surge
                    else settings.non_critical_warning_persistence_samples
                )
                effective_req_persist = req_persist
                sustained_plateau_elevation = (
                    features.short.sample_count >= req_persist
                    and (features.short.min_ppm - features.medium.min_ppm) >= 45.0
                    and features.short.baseline_delta_ppm >= 50.0
                    and features.short.drop_from_peak_ppm < 35.0
                )
                persistence_met = (
                    features.short.consecutive_elevated_rising_samples >= req_persist
                    or features.medium.consecutive_elevated_rising_samples >= req_persist
                    or sustained_plateau_elevation
                    or (
                        features.short.fraction_above_early_warning >= 0.5
                        and features.short.recent_slope_ppm_per_sec >= -0.2
                        and features.short.current_ppm >= settings.elevated_warning_ppm
                    )
                )
                if not persistence_met:
                    ml_leak = LeakClass.NO_LEAK
                    ml_risk = RiskLevel.LOW
                    persistence_suppressed = True

        # Conservative fusion: rules enforce an inviolable floor
        final_leak = _max_leak_class(ml_leak, rules_result.min_leak_class)
        final_risk = _max_risk(ml_risk, rules_result.min_risk_level)

        if (
            rules_result.critical_override
            and RISK_ORDER[rules_result.min_risk_level] > RISK_ORDER[ml_risk]
        ):
            detection_source = DetectionSource.SAFETY_OVERRIDE
        else:
            detection_source = DetectionSource.HYBRID_ML_AND_RULES

        if recovery_suppressed and final_leak == LeakClass.NO_LEAK:
            reasons.append(
                "Transient concentration spike is actively decaying/recovering toward baseline; "
                "classified as NO_LEAK."
            )
        elif persistence_suppressed and final_leak == LeakClass.NO_LEAK:
            reasons.append(
                "Non-critical elevation has not met persistence requirement "
                f"({effective_req_persist} consecutive elevated rising "
                "samples); continuing baseline monitoring."
            )
        elif transient_spike and final_leak == LeakClass.NO_LEAK:
            reasons.append(
                "Detected brief transient ambient spike that decayed/remained non-persistent; "
                "classified as NO_LEAK."
            )
        elif ml_leak != LeakClass.NO_LEAK:
            reasons.append(
                f"ML classifier predicted {ml_leak.value} (p={ml_result.confidence:.2f}, "
                f"anomaly_score={anomaly_score:.2f})."
            )
        elif not reasons:
            reasons.append(
                f"Concentration ({features.short.current_ppm:.1f} ppm) and dynamics "
                "match normal baseline."
            )

        if rules_result.critical_override:
            confidence = round(max(ml_result.confidence, 0.90), 4)
        else:
            confidence = ml_result.confidence

    leak_detected = final_leak != LeakClass.NO_LEAK
    if leak_detected:
        action = RISK_TO_ACTION[final_risk]
    elif rules_result.is_uncalibrated_hardware:
        action = RecommendedAction.CALIBRATE_HARDWARE_SENSOR
    else:
        action = RecommendedAction.NORMAL_MONITORING

    risk_score = _compute_normalized_risk_score(
        risk_level=final_risk,
        leak_class=final_leak,
        features=features,
        ml_result=ml_result,
        rules_result=rules_result,
        settings=settings,
    )

    assessment = AssessmentResult(
        leak_detected=leak_detected,
        leak_class=final_leak,
        risk_level=final_risk,
        risk_score=risk_score,
        confidence=round(float(confidence), 4),
        recommended_action=action,
        sensor_health_status=rules_result.sensor_health_status,
    )
    diagnostics = DiagnosticsResult(
        detection_source=detection_source,
        triggered_rules=rules_result.triggered_rules,
        ml_class_probabilities=probs,
        anomaly_score=round(float(anomaly_score), 4),
        transient_spike_detected=transient_spike,
        reasons=reasons,
    )
    return assessment, diagnostics
