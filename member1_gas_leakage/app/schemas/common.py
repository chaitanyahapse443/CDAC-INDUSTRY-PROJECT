"""Shared enums and UTC timestamp validators for Member 1 schemas."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator


def ensure_utc_datetime(value: datetime) -> datetime:
    """Validate that a datetime is timezone-aware and normalize it to UTC.

    Naive datetimes without timezone information are rejected so callers must
    provide explicit ISO-8601 UTC/offset timestamps.
    """
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            "Timestamp must include explicit timezone information (e.g., 'Z' or '+00:00')."
        )
    return value.astimezone(UTC)


UTCDatetime = Annotated[datetime, AfterValidator(ensure_utc_datetime)]


class DataSourceType(StrEnum):
    """Explicit telemetry provenance distinguishing simulated data from physical hardware."""

    SIMULATED = "SIMULATED"
    HARDWARE = "HARDWARE"


class VentilationLevel(StrEnum):
    """Enclosure ventilation intensity affecting LPG dispersion rate."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class SimulationScenario(StrEnum):
    """Supported software simulation scenarios."""

    NORMAL = "NORMAL"
    AMBIENT_SPIKE = "AMBIENT_SPIKE"
    SLOW_LEAK = "SLOW_LEAK"
    MODERATE_LEAK = "MODERATE_LEAK"
    CRITICAL_BURST_LEAK = "CRITICAL_BURST_LEAK"
    INTERMITTENT_LEAK = "INTERMITTENT_LEAK"
    SENSOR_FAULT = "SENSOR_FAULT"


class SensorFaultType(StrEnum):
    """Specific fault modes injectable during SENSOR_FAULT simulations."""

    FLATLINE = "FLATLINE"
    STUCK_ZERO = "STUCK_ZERO"
    SATURATED = "SATURATED"
    MISSING_VALUES = "MISSING_VALUES"
    NEGATIVE_OR_INVALID = "NEGATIVE_OR_INVALID"


class GroundTruthState(StrEnum):
    """Per-sample ground truth label emitted by the simulator for evaluation only."""

    NORMAL = "NORMAL"
    AMBIENT_SPIKE = "AMBIENT_SPIKE"
    SLOW_LEAK = "SLOW_LEAK"
    MODERATE_LEAK = "MODERATE_LEAK"
    CRITICAL_LEAK = "CRITICAL_LEAK"
    SENSOR_FAULT = "SENSOR_FAULT"


class LeakClass(StrEnum):
    """Public leakage classification emitted by Member 1 inference."""

    NO_LEAK = "NO_LEAK"
    SLOW_LEAK = "SLOW_LEAK"
    MODERATE_LEAK = "MODERATE_LEAK"
    CRITICAL_LEAK = "CRITICAL_LEAK"
    SENSOR_FAULT = "SENSOR_FAULT"


class RiskLevel(StrEnum):
    """Discrete safety risk severity level."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class SensorHealthStatus(StrEnum):
    """Operational reliability status of the gas sensor stream."""

    OK = "OK"
    DEGRADED = "DEGRADED"
    FAULTY = "FAULTY"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class DetectionSource(StrEnum):
    """Indicates which detection layer(s) produced the final decision."""

    RULES_ONLY = "RULES_ONLY"
    ML_ONLY = "ML_ONLY"
    HYBRID_ML_AND_RULES = "HYBRID_ML_AND_RULES"
    SAFETY_OVERRIDE = "SAFETY_OVERRIDE"


class RecommendedAction(StrEnum):
    """Actionable safety guidance corresponding to the assessment."""

    NORMAL_MONITORING = "NORMAL_MONITORING"
    INSPECT_VALVE_AND_VENTILATE = "INSPECT_VALVE_AND_VENTILATE"
    SHUT_OFF_VALVE_AND_VENTILATE = "SHUT_OFF_VALVE_AND_VENTILATE"
    EVACUATE_AND_EMERGENCY_SHUTOFF = "EVACUATE_AND_EMERGENCY_SHUTOFF"
    CHECK_SENSOR_HARDWARE = "CHECK_SENSOR_HARDWARE"
    COLLECT_MORE_SAMPLES_AND_VERIFY_SENSOR = "COLLECT_MORE_SAMPLES_AND_VERIFY_SENSOR"
    CALIBRATE_HARDWARE_SENSOR = "CALIBRATE_HARDWARE_SENSOR"
