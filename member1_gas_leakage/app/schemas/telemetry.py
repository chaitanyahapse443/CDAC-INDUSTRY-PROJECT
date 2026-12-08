"""Telemetry ingestion request schemas (hardware-agnostic)."""

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import DataSourceType, UTCDatetime, VentilationLevel


class SensorMetadata(BaseModel):
    """Metadata describing the gas sensor source and calibration state."""

    model_config = ConfigDict(extra="forbid")

    sensor_id: str = Field(..., min_length=1, max_length=64, examples=["SIM-MQ6-01"])
    sensor_model: str = Field(
        default="MQ-6_EQUIVALENT",
        min_length=1,
        max_length=64,
        examples=["MQ-6_EQUIVALENT"],
    )
    sampling_interval_sec: float = Field(default=5.0, gt=0.0, le=3600.0)
    ventilation_level: VentilationLevel = Field(default=VentilationLevel.MEDIUM)
    calibrated: bool = Field(
        default=False,
        description=(
            "Whether the sensor has been physically calibrated for ppm output. "
            "Simulated sensors default to false."
        ),
    )
    calibration_notes: str | None = Field(default=None, max_length=256)


class TelemetryReading(BaseModel):
    """Single timestamped telemetry reading accepted by the analysis endpoint.

    Extra fields (such as ground_truth_state if copied from simulation output)
    are explicitly ignored so ground-truth labels can never enter detection.
    """

    model_config = ConfigDict(extra="ignore")

    timestamp: UTCDatetime
    lpg_ppm: float | None = Field(
        default=None,
        description="LPG concentration in ppm (null indicates a missing sensor sample).",
    )
    temperature_c: float | None = Field(
        default=25.0,
        description="Ambient temperature in degrees Celsius.",
    )
    humidity_pct: float | None = Field(
        default=50.0,
        description="Ambient relative humidity in percent.",
    )


class TelemetryAnalysisRequest(BaseModel):
    """Standard request contract for /api/v1/leakage/analyze."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=128, examples=["req-9f8e7d6c-1234"])
    cylinder_id: str = Field(..., min_length=1, max_length=64, examples=["CYL-001"])
    location_id: str = Field(default="KITCHEN-MAIN", min_length=1, max_length=64)
    data_source_type: DataSourceType = Field(
        ...,
        description="Provenance of readings: SIMULATED or HARDWARE.",
    )
    sensor_metadata: SensorMetadata
    readings: list[TelemetryReading] = Field(..., min_length=1, max_length=5000)
