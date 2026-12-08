"""In-memory simulation session store for incremental dashboard playback."""

import uuid
from dataclasses import dataclass, field
from threading import Lock

from app.schemas.assessment import TelemetryAnalysisResponse
from app.schemas.common import SensorFaultType, SimulationScenario, VentilationLevel
from app.schemas.simulation import SimulationSessionState
from app.simulator.generator import GasSensorSimulator, SimulationEngineState


@dataclass
class ActiveSimulationSession:
    """Container holding a running simulation session and its latest analysis."""

    session_id: str
    cylinder_id: str
    location_id: str
    window_size_samples: int
    engine_state: SimulationEngineState
    latest_analysis: TelemetryAnalysisResponse | None = field(default=None)


class SimulationSessionStore:
    """Thread-safe bounded registry of active incremental simulation sessions."""

    def __init__(self, max_sessions: int = 100) -> None:
        self._max_sessions = max_sessions
        self._sessions: dict[str, ActiveSimulationSession] = {}
        self._lock = Lock()

    def create_session(
        self,
        cylinder_id: str,
        location_id: str,
        scenario: SimulationScenario,
        sampling_interval_sec: float,
        ventilation_level: VentilationLevel,
        leak_onset_sec: int | None,
        fault_type: SensorFaultType | None,
        random_seed: int | None,
        window_size_samples: int = 36,
    ) -> ActiveSimulationSession:
        """Create and register a new simulation session."""
        session_id = f"simsess-{uuid.uuid4().hex[:10]}"
        engine_state = GasSensorSimulator.create_state(
            scenario=scenario,
            sampling_interval_sec=sampling_interval_sec,
            ventilation_level=ventilation_level,
            leak_onset_sec=leak_onset_sec,
            fault_type=fault_type,
            random_seed=random_seed,
        )
        session = ActiveSimulationSession(
            session_id=session_id,
            cylinder_id=cylinder_id,
            location_id=location_id,
            window_size_samples=window_size_samples,
            engine_state=engine_state,
        )
        with self._lock:
            if len(self._sessions) >= self._max_sessions:
                oldest_id = next(iter(self._sessions))
                del self._sessions[oldest_id]
            self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> ActiveSimulationSession | None:
        """Fetch an active session by ID."""
        with self._lock:
            return self._sessions.get(session_id)

    def delete_session(self, session_id: str) -> bool:
        """Remove an active session by ID."""
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                return True
            return False

    @staticmethod
    def to_state_schema(session: ActiveSimulationSession) -> SimulationSessionState:
        """Convert an active session to the public API state schema."""
        state = session.engine_state
        recent = state.readings_history[-session.window_size_samples :]
        return SimulationSessionState(
            session_id=session.session_id,
            cylinder_id=session.cylinder_id,
            location_id=session.location_id,
            scenario=state.scenario,
            sampling_interval_sec=state.sampling_interval_sec,
            ventilation_level=state.ventilation_level,
            leak_onset_sec=state.leak_onset_sec,
            fault_type=state.fault_type,
            step_index=state.step_index,
            elapsed_sec=state.elapsed_sec,
            total_readings_generated=len(state.readings_history),
            latest_readings=recent,
            latest_analysis=session.latest_analysis,
        )
