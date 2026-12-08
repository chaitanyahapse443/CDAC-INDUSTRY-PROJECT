"""Assessment response schemas exposed to Member 3 and Member 4."""

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import (
    DataSourceType,
    DetectionSource,
    LeakClass,
    RecommendedAction,
    RiskLevel,
    SensorHealthStatus,
    UTCDatetime,
)


class AssessmentResult(BaseModel):
    """Core leakage risk evaluation consumed by Member 3 (CHI) and Member 4 (Dashboard/Alerts)."""

    model_config = ConfigDict(extra="forbid")

    leak_detected: bool
    leak_class: LeakClass
    risk_level: RiskLevel
    risk_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description=(
            "Module-specific normalized risk score (0-100) for Member 3's Cylinder Health Index "
            "fusion. Not a certified physical risk probability."
        ),
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    recommended_action: RecommendedAction
    sensor_health_status: SensorHealthStatus


class TelemetrySummary(BaseModel):
    """Aggregated telemetry statistics for the analyzed window."""

    model_config = ConfigDict(extra="forbid")

    window_start: UTCDatetime
    window_end: UTCDatetime
    sample_count: int = Field(..., ge=1)
    latest_lpg_ppm: float | None = None
    max_lpg_ppm: float | None = None
    mean_lpg_ppm: float | None = None
    rate_of_change_ppm_per_sec: float = 0.0


class DiagnosticsResult(BaseModel):
    """Explainability and internal diagnostic details."""

    model_config = ConfigDict(extra="forbid")

    detection_source: DetectionSource
    triggered_rules: list[str] = Field(default_factory=list)
    ml_class_probabilities: dict[str, float] = Field(default_factory=dict)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    transient_spike_detected: bool = False
    reasons: list[str] = Field(default_factory=list)


class TelemetryAnalysisResponse(BaseModel):
    """Standard response contract for /api/v1/leakage/analyze."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    cylinder_id: str
    assessed_at: UTCDatetime
    data_source_type: DataSourceType
    model_version: str
    assessment: AssessmentResult
    telemetry_summary: TelemetrySummary
    diagnostics: DiagnosticsResult
