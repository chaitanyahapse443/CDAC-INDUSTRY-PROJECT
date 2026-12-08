"""Leakage analysis and software simulation endpoints (/api/v1/leakage/*)."""

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Request, status

from app.detection.service import LeakageDetectionService
from app.schemas.assessment import TelemetryAnalysisResponse
from app.schemas.common import DataSourceType
from app.schemas.simulation import (
    SimulateGenerateRequest,
    SimulateGenerateResponse,
    SimulateStepRequest,
    SimulateStepResponse,
    SimulationParameters,
    SimulationSessionCreateRequest,
    SimulationSessionState,
)
from app.schemas.telemetry import SensorMetadata, TelemetryAnalysisRequest, TelemetryReading
from app.simulator.generator import GasSensorSimulator
from app.simulator.session_store import SimulationSessionStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/leakage", tags=["Leakage Detection & Simulation"])


@router.post(
    "/analyze",
    response_model=TelemetryAnalysisResponse,
    summary="Analyze LPG gas sensor telemetry window",
)
def analyze_telemetry(
    payload: TelemetryAnalysisRequest,
    request: Request,
) -> TelemetryAnalysisResponse:
    """Analyze simulated or hardware gas sensor readings for leakage and sensor faults."""
    start = time.perf_counter()
    detection_service: LeakageDetectionService = request.app.state.detection_service
    response = detection_service.analyze(payload)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    logger.info(
        "Telemetry analysis completed",
        extra={
            "request_id": payload.request_id,
            "cylinder_id": payload.cylinder_id,
            "data_source_type": payload.data_source_type.value,
            "endpoint": "/api/v1/leakage/analyze",
            "latency_ms": latency_ms,
        },
    )
    return response


@router.post(
    "/simulate/generate",
    response_model=SimulateGenerateResponse,
    summary="Generate a synthetic LPG telemetry scenario episode",
)
def generate_simulation(payload: SimulateGenerateRequest) -> SimulateGenerateResponse:
    """Generate deterministic software-simulated gas telemetry with ground-truth labels."""
    readings = GasSensorSimulator.generate_episode(
        scenario=payload.scenario,
        duration_sec=payload.duration_sec,
        sampling_interval_sec=payload.sampling_interval_sec,
        ventilation_level=payload.ventilation_level,
        leak_onset_sec=payload.leak_onset_sec,
        fault_type=payload.fault_type,
        random_seed=payload.random_seed,
        start_time=payload.start_time,
    )
    return SimulateGenerateResponse(
        simulation_id=f"sim-{uuid.uuid4().hex[:10]}",
        cylinder_id=payload.cylinder_id,
        location_id=payload.location_id,
        data_source_type=DataSourceType.SIMULATED,
        scenario=payload.scenario,
        simulation_parameters=SimulationParameters(
            duration_sec=payload.duration_sec,
            sampling_interval_sec=payload.sampling_interval_sec,
            leak_onset_sec=payload.leak_onset_sec,
            ventilation_level=payload.ventilation_level,
            fault_type=payload.fault_type,
            random_seed=payload.random_seed,
        ),
        readings=readings,
    )


@router.post(
    "/simulate/sessions",
    response_model=SimulationSessionState,
    status_code=status.HTTP_201_CREATED,
    summary="Create an incremental simulation session",
)
def create_simulation_session(
    payload: SimulationSessionCreateRequest,
    request: Request,
) -> SimulationSessionState:
    """Initialize a stateful simulation session for step-by-step dashboard streaming."""
    store: SimulationSessionStore = request.app.state.session_store
    session = store.create_session(
        cylinder_id=payload.cylinder_id,
        location_id=payload.location_id,
        scenario=payload.scenario,
        sampling_interval_sec=payload.sampling_interval_sec,
        ventilation_level=payload.ventilation_level,
        leak_onset_sec=payload.leak_onset_sec,
        fault_type=payload.fault_type,
        random_seed=payload.random_seed,
        window_size_samples=payload.window_size_samples,
    )
    return store.to_state_schema(session)


@router.get(
    "/simulate/sessions/{session_id}",
    response_model=SimulationSessionState,
    summary="Retrieve active simulation session state",
)
def get_simulation_session(session_id: str, request: Request) -> SimulationSessionState:
    """Fetch current step state, buffered readings, and latest assessment for a session."""
    store: SimulationSessionStore = request.app.state.session_store
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Simulation session '{session_id}' not found.",
        )
    return store.to_state_schema(session)


@router.delete(
    "/simulate/sessions/{session_id}",
    summary="Terminate and remove a simulation session",
)
def delete_simulation_session(session_id: str, request: Request) -> dict[str, str]:
    """Delete an active simulation session."""
    store: SimulationSessionStore = request.app.state.session_store
    if not store.delete_session(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Simulation session '{session_id}' not found.",
        )
    return {"status": "deleted", "session_id": session_id}


@router.post(
    "/simulate/step",
    response_model=SimulateStepResponse,
    summary="Advance a simulation session and optionally run leakage detection",
)
def step_simulation(
    payload: SimulateStepRequest,
    request: Request,
) -> SimulateStepResponse:
    """Advance simulation by N steps and analyze the buffered rolling window."""
    store: SimulationSessionStore = request.app.state.session_store
    detection_service: LeakageDetectionService = request.app.state.detection_service

    if payload.session_id is not None:
        session = store.get_session(payload.session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Simulation session '{payload.session_id}' not found.",
            )
    else:
        session = store.create_session(
            cylinder_id=payload.cylinder_id,
            location_id=payload.location_id,
            scenario=payload.scenario,
            sampling_interval_sec=payload.sampling_interval_sec,
            ventilation_level=payload.ventilation_level,
            leak_onset_sec=payload.leak_onset_sec,
            fault_type=payload.fault_type,
            random_seed=payload.random_seed,
        )

    new_readings = GasSensorSimulator.step(session.engine_state, steps=payload.steps)

    analysis_result: TelemetryAnalysisResponse | None = None
    if payload.run_analysis:
        window_readings = session.engine_state.readings_history[-session.window_size_samples :]
        # Strip ground truth implicitly via TelemetryReading schema (never fed to ML/rules)
        telemetry_inputs = [
            TelemetryReading(
                timestamp=r.timestamp,
                lpg_ppm=r.lpg_ppm,
                temperature_c=r.temperature_c,
                humidity_pct=r.humidity_pct,
            )
            for r in window_readings
        ]
        analysis_req = TelemetryAnalysisRequest(
            request_id=f"step-{session.session_id}-{session.engine_state.step_index}",
            cylinder_id=session.cylinder_id,
            location_id=session.location_id,
            data_source_type=DataSourceType.SIMULATED,
            sensor_metadata=SensorMetadata(
                sensor_id=f"SIM-{session.cylinder_id}",
                sensor_model="MQ-6_EQUIVALENT",
                sampling_interval_sec=session.engine_state.sampling_interval_sec,
                ventilation_level=session.engine_state.ventilation_level,
                calibrated=False,
                calibration_notes="Software simulation stream",
            ),
            readings=telemetry_inputs,
        )
        analysis_result = detection_service.analyze(analysis_req)
        session.latest_analysis = analysis_result

    return SimulateStepResponse(
        session_id=session.session_id,
        cylinder_id=session.cylinder_id,
        data_source_type=DataSourceType.SIMULATED,
        scenario=session.engine_state.scenario,
        step_index=session.engine_state.step_index,
        elapsed_sec=session.engine_state.elapsed_sec,
        new_readings=new_readings,
        analysis=analysis_result,
    )
