"""Tests for the software gas sensor simulator and scenario generator."""

from datetime import UTC, datetime

import pytest

from app.schemas.common import (
    DataSourceType,
    GroundTruthState,
    SensorFaultType,
    SimulationScenario,
    VentilationLevel,
)
from app.simulator.generator import GasSensorSimulator


@pytest.mark.parametrize("scenario", list(SimulationScenario))
def test_all_scenarios_generate_simulated_provenance(scenario: SimulationScenario) -> None:
    """Every simulation scenario must emit SIMULATED provenance and valid ground truth."""
    readings = GasSensorSimulator.generate_episode(
        scenario=scenario,
        duration_sec=150,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.MEDIUM,
        leak_onset_sec=30,
        random_seed=123,
    )
    assert len(readings) == 31
    assert all(r.data_source_type == DataSourceType.SIMULATED for r in readings)
    assert all(r.ground_truth_scenario == scenario for r in readings)


def test_simulation_is_deterministic_with_seed() -> None:
    """Identical seeds and parameters must produce bit-for-bit identical episodes."""
    t0 = datetime(2026, 12, 8, 0, 0, 0, tzinfo=UTC)
    ep1 = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.SLOW_LEAK,
        duration_sec=120,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.LOW,
        leak_onset_sec=20,
        random_seed=99,
        start_time=t0,
    )
    ep2 = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.SLOW_LEAK,
        duration_sec=120,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.LOW,
        leak_onset_sec=20,
        random_seed=99,
        start_time=t0,
    )
    assert ep1 == ep2


def test_ventilation_reduces_steady_concentration() -> None:
    """Higher ventilation should disperse a slow leak more strongly than low ventilation."""
    low_vent = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.MODERATE_LEAK,
        duration_sec=240,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.LOW,
        leak_onset_sec=20,
        random_seed=77,
    )
    high_vent = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.MODERATE_LEAK,
        duration_sec=240,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.HIGH,
        leak_onset_sec=20,
        random_seed=77,
    )
    assert low_vent[-1].lpg_ppm is not None and high_vent[-1].lpg_ppm is not None
    assert low_vent[-1].lpg_ppm > high_vent[-1].lpg_ppm


def test_ambient_spike_decays_back_toward_baseline() -> None:
    """Ambient spike peaks briefly and decays back toward normal baseline."""
    ep = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.AMBIENT_SPIKE,
        duration_sec=300,
        sampling_interval_sec=5.0,
        ventilation_level=VentilationLevel.HIGH,
        leak_onset_sec=40,
        random_seed=11,
    )
    ppms = [r.lpg_ppm for r in ep if r.lpg_ppm is not None]
    peak_idx = ppms.index(max(ppms))
    assert max(ppms) > ppms[0] + 60.0
    assert ppms[-1] < ppms[peak_idx] * 0.5
    assert ep[-1].ground_truth_state == GroundTruthState.NORMAL


@pytest.mark.parametrize("fault_type", list(SensorFaultType))
def test_all_sensor_fault_modes(fault_type: SensorFaultType) -> None:
    """Each fault mode injects the expected fault signature after onset."""
    ep = GasSensorSimulator.generate_episode(
        scenario=SimulationScenario.SENSOR_FAULT,
        duration_sec=120,
        sampling_interval_sec=5.0,
        leak_onset_sec=20,
        fault_type=fault_type,
        random_seed=55,
    )
    fault_readings = [r for r in ep if r.ground_truth_state == GroundTruthState.SENSOR_FAULT]
    assert len(fault_readings) > 0
    if fault_type == SensorFaultType.STUCK_ZERO:
        assert all(r.lpg_ppm == 0.0 for r in fault_readings)
    elif fault_type == SensorFaultType.FLATLINE:
        vals = {r.lpg_ppm for r in fault_readings}
        assert len(vals) == 1
    elif fault_type == SensorFaultType.SATURATED:
        assert all(r.lpg_ppm is not None and r.lpg_ppm >= 20000.0 for r in fault_readings)
    elif fault_type == SensorFaultType.NEGATIVE_OR_INVALID:
        assert all(r.lpg_ppm is not None and r.lpg_ppm < 0.0 for r in fault_readings)
    elif fault_type == SensorFaultType.MISSING_VALUES:
        assert any(r.lpg_ppm is None for r in fault_readings)
