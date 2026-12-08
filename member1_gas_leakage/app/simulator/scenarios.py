"""Scenario definitions and physical box-model dynamics for LPG simulation."""

from dataclasses import dataclass

from app.schemas.common import SensorFaultType, SimulationScenario, VentilationLevel

VENTILATION_DECAY_RATES: dict[VentilationLevel, float] = {
    VentilationLevel.LOW: 0.0045,     # Slow air exchange -> higher buildup
    VentilationLevel.MEDIUM: 0.0120,  # Typical kitchen ventilation
    VentilationLevel.HIGH: 0.0280,    # Exhaust fan / open window
}


@dataclass(frozen=True)
class ScenarioPhysicsProfile:
    """Parameters governing concentration emission and dynamics for a scenario."""

    scenario: SimulationScenario
    emission_rate_range: tuple[float, float]  # ppm/sec input before dispersion
    spike_duration_sec_range: tuple[float, float] = (0.0, 0.0)
    intermittent_on_sec: float = 0.0
    intermittent_off_sec: float = 0.0
    noise_std_base: float = 2.5


SCENARIO_PROFILES: dict[SimulationScenario, ScenarioPhysicsProfile] = {
    SimulationScenario.NORMAL: ScenarioPhysicsProfile(
        scenario=SimulationScenario.NORMAL,
        emission_rate_range=(0.0, 0.0),
        noise_std_base=2.5,
    ),
    SimulationScenario.AMBIENT_SPIKE: ScenarioPhysicsProfile(
        scenario=SimulationScenario.AMBIENT_SPIKE,
        emission_rate_range=(12.0, 26.0),
        spike_duration_sec_range=(8.0, 14.0),
        noise_std_base=3.0,
    ),
    SimulationScenario.SLOW_LEAK: ScenarioPhysicsProfile(
        scenario=SimulationScenario.SLOW_LEAK,
        emission_rate_range=(3.0, 7.5),
        noise_std_base=2.8,
    ),
    SimulationScenario.MODERATE_LEAK: ScenarioPhysicsProfile(
        scenario=SimulationScenario.MODERATE_LEAK,
        emission_rate_range=(14.0, 32.0),
        noise_std_base=3.5,
    ),
    SimulationScenario.CRITICAL_BURST_LEAK: ScenarioPhysicsProfile(
        scenario=SimulationScenario.CRITICAL_BURST_LEAK,
        emission_rate_range=(65.0, 160.0),
        noise_std_base=5.0,
    ),
    SimulationScenario.INTERMITTENT_LEAK: ScenarioPhysicsProfile(
        scenario=SimulationScenario.INTERMITTENT_LEAK,
        emission_rate_range=(10.0, 24.0),
        intermittent_on_sec=25.0,
        intermittent_off_sec=20.0,
        noise_std_base=3.2,
    ),
    SimulationScenario.SENSOR_FAULT: ScenarioPhysicsProfile(
        scenario=SimulationScenario.SENSOR_FAULT,
        emission_rate_range=(0.0, 0.0),
        noise_std_base=2.5,
    ),
}


DEFAULT_FAULT_ROTATION: tuple[SensorFaultType, ...] = (
    SensorFaultType.FLATLINE,
    SensorFaultType.STUCK_ZERO,
    SensorFaultType.SATURATED,
    SensorFaultType.MISSING_VALUES,
    SensorFaultType.NEGATIVE_OR_INVALID,
)
