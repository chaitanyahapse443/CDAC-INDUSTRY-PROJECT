"""Deterministic software-based LPG gas sensor simulator."""

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np

from app.schemas.common import (
    DataSourceType,
    GroundTruthState,
    SensorFaultType,
    SimulationScenario,
    VentilationLevel,
)
from app.schemas.simulation import SimulatedReading
from app.simulator.scenarios import (
    DEFAULT_FAULT_ROTATION,
    SCENARIO_PROFILES,
    VENTILATION_DECAY_RATES,
)


@dataclass
class SimulationEngineState:
    """Mutable internal state allowing both batch generation and incremental stepping."""

    scenario: SimulationScenario
    sampling_interval_sec: float
    ventilation_level: VentilationLevel
    leak_onset_sec: int
    fault_type: SensorFaultType | None
    start_time: datetime
    rng: np.random.Generator

    # Sampled episode parameters (fixed deterministically at init from rng)
    base_ambient_ppm: float = 0.0
    base_temp_c: float = 26.0
    base_humidity_pct: float = 52.0
    emission_rate: float = 0.0
    spike_duration_sec: float = 0.0
    flatline_value: float = 42.0
    phase_offset: float = 0.0

    # Dynamic state evolving over time
    step_index: int = 0
    elapsed_sec: float = 0.0
    current_true_ppm: float = 0.0
    drift_walk_ppm: float = 0.0
    readings_history: list[SimulatedReading] = field(default_factory=list)


class GasSensorSimulator:
    """Software simulator generating synthetic LPG, temperature, and humidity streams.

    Every emitted reading explicitly carries `data_source_type=SIMULATED` and a
    `ground_truth_state` label strictly for offline training/evaluation.
    """

    @staticmethod
    def create_state(
        scenario: SimulationScenario,
        sampling_interval_sec: float = 5.0,
        ventilation_level: VentilationLevel = VentilationLevel.MEDIUM,
        leak_onset_sec: int | None = 60,
        fault_type: SensorFaultType | None = None,
        random_seed: int | None = None,
        start_time: datetime | None = None,
    ) -> SimulationEngineState:
        """Initialize a deterministic simulation state from scenario configuration."""
        rng = np.random.default_rng(random_seed)
        profile = SCENARIO_PROFILES[scenario]

        effective_onset = 60 if leak_onset_sec is None else leak_onset_sec
        if scenario == SimulationScenario.SENSOR_FAULT and fault_type is None:
            fault_idx = int(rng.integers(0, len(DEFAULT_FAULT_ROTATION)))
            fault_type = DEFAULT_FAULT_ROTATION[fault_idx]

        base_ambient = float(rng.uniform(14.0, 42.0))
        base_temp = float(rng.uniform(21.0, 34.0))
        base_humidity = float(rng.uniform(35.0, 72.0))
        emission_rate = float(rng.uniform(*profile.emission_rate_range))
        spike_duration = float(rng.uniform(*profile.spike_duration_sec_range))
        flatline_val = float(rng.uniform(25.0, 65.0))
        phase_offset = float(rng.uniform(0.0, 2.0 * math.pi))

        t0 = start_time.astimezone(UTC) if start_time is not None else datetime.now(UTC)

        return SimulationEngineState(
            scenario=scenario,
            sampling_interval_sec=sampling_interval_sec,
            ventilation_level=ventilation_level,
            leak_onset_sec=effective_onset,
            fault_type=fault_type,
            start_time=t0,
            rng=rng,
            base_ambient_ppm=base_ambient,
            base_temp_c=base_temp,
            base_humidity_pct=base_humidity,
            emission_rate=emission_rate,
            spike_duration_sec=spike_duration,
            flatline_value=flatline_val,
            phase_offset=phase_offset,
            current_true_ppm=base_ambient,
        )

    @staticmethod
    def step(state: SimulationEngineState, steps: int = 1) -> list[SimulatedReading]:
        """Advance simulation state by `steps` intervals and return newly generated readings."""
        generated: list[SimulatedReading] = []
        dt = state.sampling_interval_sec
        k_vent = VENTILATION_DECAY_RATES[state.ventilation_level]
        profile = SCENARIO_PROFILES[state.scenario]

        for _ in range(steps):
            t_sec = state.step_index * dt
            timestamp = state.start_time + timedelta(seconds=t_sec)

            # Diurnal/environmental drift + random walk
            temp_c = (
                state.base_temp_c
                + 1.5 * math.sin(t_sec / 600.0 + state.phase_offset)
                + float(state.rng.normal(0.0, 0.15))
            )
            humidity_pct = float(
                np.clip(
                    state.base_humidity_pct
                    - 2.0 * math.sin(t_sec / 600.0 + state.phase_offset)
                    + float(state.rng.normal(0.0, 0.4)),
                    5.0,
                    98.0,
                )
            )
            state.drift_walk_ppm = float(
                np.clip(state.drift_walk_ppm + state.rng.normal(0.0, 0.35), -8.0, 8.0)
            )
            env_offset = 0.35 * (temp_c - state.base_temp_c) + 0.08 * (
                humidity_pct - state.base_humidity_pct
            )
            local_baseline = max(5.0, state.base_ambient_ppm + state.drift_walk_ppm + env_offset)

            # Compute instantaneous emission rate Q(t) and ground-truth state
            q_emission = 0.0
            gt_state = GroundTruthState.NORMAL

            if state.scenario == SimulationScenario.NORMAL:
                q_emission = 0.0
                gt_state = GroundTruthState.NORMAL

            elif state.scenario == SimulationScenario.AMBIENT_SPIKE:
                if state.leak_onset_sec <= t_sec < state.leak_onset_sec + state.spike_duration_sec:
                    q_emission = state.emission_rate
                    gt_state = GroundTruthState.AMBIENT_SPIKE
                elif (
                    t_sec >= state.leak_onset_sec + state.spike_duration_sec
                    and state.current_true_ppm > local_baseline + 25.0
                ):
                    q_emission = 0.0
                    gt_state = GroundTruthState.AMBIENT_SPIKE
                else:
                    q_emission = 0.0
                    gt_state = GroundTruthState.NORMAL

            elif state.scenario == SimulationScenario.SLOW_LEAK:
                if t_sec >= state.leak_onset_sec:
                    q_emission = state.emission_rate
                    gt_state = GroundTruthState.SLOW_LEAK

            elif state.scenario == SimulationScenario.MODERATE_LEAK:
                if t_sec >= state.leak_onset_sec:
                    q_emission = state.emission_rate
                    gt_state = GroundTruthState.MODERATE_LEAK

            elif state.scenario == SimulationScenario.CRITICAL_BURST_LEAK:
                if t_sec >= state.leak_onset_sec:
                    q_emission = state.emission_rate
                    gt_state = GroundTruthState.CRITICAL_LEAK

            elif state.scenario == SimulationScenario.INTERMITTENT_LEAK:
                if t_sec >= state.leak_onset_sec:
                    cycle_len = profile.intermittent_on_sec + profile.intermittent_off_sec
                    cycle_pos = (t_sec - state.leak_onset_sec) % cycle_len
                    if cycle_pos < profile.intermittent_on_sec:
                        q_emission = state.emission_rate
                    else:
                        q_emission = 0.0
                    gt_state = (
                        GroundTruthState.MODERATE_LEAK
                        if state.emission_rate >= 16.0
                        else GroundTruthState.SLOW_LEAK
                    )

            elif state.scenario == SimulationScenario.SENSOR_FAULT:
                q_emission = 0.0
                gt_state = (
                    GroundTruthState.SENSOR_FAULT
                    if t_sec >= state.leak_onset_sec
                    else GroundTruthState.NORMAL
                )

            # First-order box-model concentration update
            if state.step_index > 0:
                # Localized ambient puffs (e.g. lighter/aerosol) dissipate via local eddy
                # mixing faster than room-wide continuous cylinder leaks after puff ends.
                effective_k = k_vent
                if (
                    state.scenario == SimulationScenario.AMBIENT_SPIKE
                    and t_sec >= state.leak_onset_sec + state.spike_duration_sec
                ):
                    effective_k = max(k_vent * 4.5, 0.045)

                decay = math.exp(-effective_k * dt)
                steady_gain = (q_emission / effective_k) * (1.0 - decay)
                state.current_true_ppm = (
                    local_baseline
                    + (state.current_true_ppm - local_baseline) * decay
                    + steady_gain
                )
            else:
                state.current_true_ppm = local_baseline

            # Add realistic measurement noise proportional to signal level
            noise_std = profile.noise_std_base + 0.015 * max(0.0, state.current_true_ppm)
            measured_ppm: float | None = max(
                1.0, state.current_true_ppm + float(state.rng.normal(0.0, noise_std))
            )
            measured_temp: float | None = round(temp_c, 2)
            measured_humidity: float | None = round(humidity_pct, 2)

            # Inject sensor faults after fault onset
            if state.scenario == SimulationScenario.SENSOR_FAULT and t_sec >= state.leak_onset_sec:
                measured_ppm, measured_temp, measured_humidity = GasSensorSimulator._apply_fault(
                    state=state,
                    measured_ppm=measured_ppm,
                    measured_temp=measured_temp,
                    measured_humidity=measured_humidity,
                )

            reading = SimulatedReading(
                timestamp=timestamp,
                lpg_ppm=round(measured_ppm, 2) if measured_ppm is not None else None,
                temperature_c=measured_temp,
                humidity_pct=measured_humidity,
                data_source_type=DataSourceType.SIMULATED,
                ground_truth_state=gt_state,
                ground_truth_scenario=state.scenario,
            )
            generated.append(reading)
            state.readings_history.append(reading)

            state.step_index += 1
            state.elapsed_sec = state.step_index * dt

        return generated

    @staticmethod
    def _apply_fault(
        state: SimulationEngineState,
        measured_ppm: float,
        measured_temp: float,
        measured_humidity: float,
    ) -> tuple[float | None, float | None, float | None]:
        """Inject deterministic fault behavior based on fault_type."""
        fault = state.fault_type or SensorFaultType.FLATLINE
        if fault == SensorFaultType.FLATLINE:
            return state.flatline_value, measured_temp, measured_humidity
        if fault == SensorFaultType.STUCK_ZERO:
            return 0.0, measured_temp, measured_humidity
        if fault == SensorFaultType.SATURATED:
            return 22500.0 + float(state.rng.uniform(0.0, 500.0)), measured_temp, measured_humidity
        if fault == SensorFaultType.MISSING_VALUES:
            # 60% missing LPG readings during fault
            if float(state.rng.random()) < 0.60:
                return None, measured_temp, measured_humidity
            return measured_ppm, measured_temp, measured_humidity
        if fault == SensorFaultType.NEGATIVE_OR_INVALID:
            return -abs(float(state.rng.uniform(5.0, 120.0))), measured_temp, measured_humidity
        return measured_ppm, measured_temp, measured_humidity

    @classmethod
    def generate_episode(
        cls,
        scenario: SimulationScenario,
        duration_sec: int = 300,
        sampling_interval_sec: float = 5.0,
        ventilation_level: VentilationLevel = VentilationLevel.MEDIUM,
        leak_onset_sec: int | None = 60,
        fault_type: SensorFaultType | None = None,
        random_seed: int | None = None,
        start_time: datetime | None = None,
    ) -> list[SimulatedReading]:
        """Generate a complete synthetic telemetry episode."""
        state = cls.create_state(
            scenario=scenario,
            sampling_interval_sec=sampling_interval_sec,
            ventilation_level=ventilation_level,
            leak_onset_sec=leak_onset_sec,
            fault_type=fault_type,
            random_seed=random_seed,
            start_time=start_time,
        )
        num_steps = max(1, int(duration_sec // sampling_interval_sec) + 1)
        return cls.step(state, steps=num_steps)
