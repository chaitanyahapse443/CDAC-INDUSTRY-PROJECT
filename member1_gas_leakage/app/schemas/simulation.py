"""Simulation generation and live session stepping schemas."""

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.assessment import TelemetryAnalysisResponse
from app.schemas.common import (
    DataSourceType,
    GroundTruthState,
    SensorFaultType,
    SimulationScenario,
    UTCDatetime,
    VentilationLevel,
)


class SimulatedReading(BaseModel):
    """Single software-generated reading with explicit provenance and ground-truth label."""

    model_config = ConfigDict(extra="forbid")

    timestamp: UTCDatetime
    lpg_ppm: float | None = None
    temperature_c: float | None = None
    humidity_pct: float | None = None
    data_source_type: DataSourceType = DataSourceType.SIMULATED
    ground_truth_state: GroundTruthState
    ground_truth_scenario: SimulationScenario


class SimulationParameters(BaseModel):
    """Configuration snapshot used to generate a simulated episode."""

    model_config = ConfigDict(extra="forbid")

    duration_sec: int
    sampling_interval_sec: float
    leak_onset_sec: int | None = None
    ventilation_level: VentilationLevel
    fault_type: SensorFaultType | None = None
    random_seed: int | None = None


class SimulateGenerateRequest(BaseModel):
    """Request body for generating a complete simulated telemetry episode."""

    model_config = ConfigDict(extra="forbid")

    cylinder_id: str = Field(default="CYL-001", min_length=1, max_length=64)
    location_id: str = Field(default="KITCHEN-MAIN", min_length=1, max_length=64)
    scenario: SimulationScenario = Field(default=SimulationScenario.NORMAL)
    duration_sec: int = Field(default=300, ge=10, le=7200)
    sampling_interval_sec: float = Field(default=5.0, ge=1.0, le=60.0)
    ventilation_level: VentilationLevel = Field(default=VentilationLevel.MEDIUM)
    leak_onset_sec: int | None = Field(default=60, ge=0, le=7200)
    fault_type: SensorFaultType | None = Field(default=None)
    random_seed: int | None = Field(default=42)
    start_time: UTCDatetime | None = None


class SimulateGenerateResponse(BaseModel):
    """Response body containing a full simulated telemetry episode."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: str
    cylinder_id: str
    location_id: str
    data_source_type: DataSourceType = DataSourceType.SIMULATED
    scenario: SimulationScenario
    simulation_parameters: SimulationParameters
    readings: list[SimulatedReading]


class SimulationSessionCreateRequest(BaseModel):
    """Request to initialize an incremental simulation playback session."""

    model_config = ConfigDict(extra="forbid")

    cylinder_id: str = Field(default="CYL-001", min_length=1, max_length=64)
    location_id: str = Field(default="KITCHEN-MAIN", min_length=1, max_length=64)
    scenario: SimulationScenario = Field(default=SimulationScenario.SLOW_LEAK)
    sampling_interval_sec: float = Field(default=5.0, ge=1.0, le=60.0)
    ventilation_level: VentilationLevel = Field(default=VentilationLevel.MEDIUM)
    leak_onset_sec: int | None = Field(default=30, ge=0, le=7200)
    fault_type: SensorFaultType | None = Field(default=None)
    random_seed: int | None = Field(default=42)
    window_size_samples: int = Field(default=36, ge=4, le=500)


class SimulationSessionState(BaseModel):
    """Snapshot of a simulation session for retrieval and monitoring."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    cylinder_id: str
    location_id: str
    data_source_type: DataSourceType = DataSourceType.SIMULATED
    scenario: SimulationScenario
    sampling_interval_sec: float
    ventilation_level: VentilationLevel
    leak_onset_sec: int | None = None
    fault_type: SensorFaultType | None = None
    step_index: int
    elapsed_sec: float
    total_readings_generated: int
    latest_readings: list[SimulatedReading]
    latest_analysis: TelemetryAnalysisResponse | None = None


class SimulateStepRequest(BaseModel):
    """Request to advance an existing session (or auto-create one) by N steps."""

    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(
        default=None,
        description="Existing session ID. If omitted, a new session is created from inline fields.",
    )
    steps: int = Field(default=1, ge=1, le=60)
    run_analysis: bool = Field(default=True)
    # Optional inline session parameters used when session_id is omitted
    cylinder_id: str = Field(default="CYL-001", min_length=1, max_length=64)
    location_id: str = Field(default="KITCHEN-MAIN", min_length=1, max_length=64)
    scenario: SimulationScenario = Field(default=SimulationScenario.SLOW_LEAK)
    sampling_interval_sec: float = Field(default=5.0, ge=1.0, le=60.0)
    ventilation_level: VentilationLevel = Field(default=VentilationLevel.MEDIUM)
    leak_onset_sec: int | None = Field(default=30, ge=0, le=7200)
    fault_type: SensorFaultType | None = None
    random_seed: int | None = Field(default=42)


class SimulateStepResponse(BaseModel):
    """Response returned after stepping an incremental simulation session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    cylinder_id: str
    data_source_type: DataSourceType = DataSourceType.SIMULATED
    scenario: SimulationScenario
    step_index: int
    elapsed_sec: float
    new_readings: list[SimulatedReading]
    analysis: TelemetryAnalysisResponse | None = None
