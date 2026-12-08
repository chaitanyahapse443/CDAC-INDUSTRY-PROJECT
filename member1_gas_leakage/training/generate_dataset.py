"""Generate episode-split synthetic LPG telemetry datasets for Member 1 training & evaluation.

Episodes are split strictly by `episode_id` into train / val / test BEFORE
sliding-window extraction to prevent temporal data leakage across splits.
"""

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from app.config import Settings, get_settings
from app.preprocessing.features import FEATURE_NAMES, extract_window_features
from app.preprocessing.validator import preprocess_telemetry
from app.schemas.common import (
    GroundTruthState,
    SimulationScenario,
    VentilationLevel,
)
from app.schemas.telemetry import TelemetryReading
from app.simulator.generator import GasSensorSimulator

SCENARIO_TO_TARGET: dict[GroundTruthState, str] = {
    GroundTruthState.NORMAL: "NO_LEAK",
    GroundTruthState.AMBIENT_SPIKE: "AMBIENT_SPIKE",
    GroundTruthState.SLOW_LEAK: "SLOW_LEAK",
    GroundTruthState.MODERATE_LEAK: "MODERATE_LEAK",
    GroundTruthState.CRITICAL_LEAK: "CRITICAL_LEAK",
}

TRAINING_SCENARIOS: tuple[SimulationScenario, ...] = (
    SimulationScenario.NORMAL,
    SimulationScenario.AMBIENT_SPIKE,
    SimulationScenario.SLOW_LEAK,
    SimulationScenario.MODERATE_LEAK,
    SimulationScenario.CRITICAL_BURST_LEAK,
    SimulationScenario.INTERMITTENT_LEAK,
)


def generate_and_save_dataset(
    settings: Settings,
    episodes_per_scenario: int = 60,
    base_seed: int = 2026,
    duration_sec: int = 300,
    sampling_interval_sec: float = 5.0,
) -> dict[str, object]:
    """Generate full synthetic episodes, split by episode, and extract window features."""
    artifacts_dir = settings.resolved_artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(base_seed)
    ventilation_cycle = (
        VentilationLevel.LOW,
        VentilationLevel.MEDIUM,
        VentilationLevel.HIGH,
    )

    raw_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    episode_meta: list[dict[str, object]] = []

    episode_counter = 0
    window_stride = 2  # Extract a window every 2 samples (10s at 5s interval)
    max_window_samples = max(
        settings.min_samples_for_analysis,
        int(settings.medium_window_sec // sampling_interval_sec) + 1,
    )

    for scenario in TRAINING_SCENARIOS:
        # Build shuffled episode indices for 60% train / 20% val / 20% test split per scenario
        indices = np.arange(episodes_per_scenario)
        rng.shuffle(indices)
        n_train = int(round(0.60 * episodes_per_scenario))
        n_val = int(round(0.20 * episodes_per_scenario))

        split_lookup: dict[int, str] = {}
        for pos, idx in enumerate(indices):
            if pos < n_train:
                split_lookup[int(idx)] = "train"
            elif pos < n_train + n_val:
                split_lookup[int(idx)] = "val"
            else:
                split_lookup[int(idx)] = "test"

        for ep_idx in range(episodes_per_scenario):
            episode_counter += 1
            episode_id = f"ep-{scenario.value.lower()}-{ep_idx:03d}"
            split_name = split_lookup[ep_idx]
            vent = ventilation_cycle[ep_idx % len(ventilation_cycle)]
            ep_seed = int(base_seed + episode_counter * 17)
            onset_sec = int(rng.integers(35, 110)) if scenario != SimulationScenario.NORMAL else 0

            start_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
            sim_readings = GasSensorSimulator.generate_episode(
                scenario=scenario,
                duration_sec=duration_sec,
                sampling_interval_sec=sampling_interval_sec,
                ventilation_level=vent,
                leak_onset_sec=onset_sec,
                random_seed=ep_seed,
                start_time=start_ts,
            )

            episode_meta.append(
                {
                    "episode_id": episode_id,
                    "scenario": scenario.value,
                    "split": split_name,
                    "ventilation_level": vent.value,
                    "leak_onset_sec": onset_sec,
                    "seed": ep_seed,
                }
            )

            for step_i, r in enumerate(sim_readings):
                raw_rows.append(
                    {
                        "episode_id": episode_id,
                        "split": split_name,
                        "step_index": step_i,
                        "elapsed_sec": step_i * sampling_interval_sec,
                        "timestamp": r.timestamp.isoformat(),
                        "lpg_ppm": r.lpg_ppm,
                        "temperature_c": r.temperature_c,
                        "humidity_pct": r.humidity_pct,
                        "ventilation_level": vent.value,
                        "data_source_type": r.data_source_type.value,
                        "ground_truth_state": r.ground_truth_state.value,
                        "ground_truth_scenario": r.ground_truth_scenario.value,
                    }
                )

            # Extract sliding-window feature rows strictly inside this single episode
            telemetry_only = [
                TelemetryReading(
                    timestamp=r.timestamp,
                    lpg_ppm=r.lpg_ppm,
                    temperature_c=r.temperature_c,
                    humidity_pct=r.humidity_pct,
                )
                for r in sim_readings
            ]

            for end_idx in range(
                settings.min_samples_for_analysis,
                len(sim_readings) + 1,
                window_stride,
            ):
                start_idx = max(0, end_idx - max_window_samples)
                window_slice = telemetry_only[start_idx:end_idx]
                gt_state = sim_readings[end_idx - 1].ground_truth_state
                target_class = SCENARIO_TO_TARGET.get(gt_state)
                if target_class is None:
                    continue

                preprocessed = preprocess_telemetry(
                    readings=window_slice,
                    ventilation_level=vent,
                    expected_interval_sec=sampling_interval_sec,
                    settings=settings,
                )
                extracted = extract_window_features(preprocessed=preprocessed, settings=settings)

                row: dict[str, object] = {
                    "episode_id": episode_id,
                    "split": split_name,
                    "scenario": scenario.value,
                    "ventilation_level": vent.value,
                    "leak_onset_sec": onset_sec,
                    "window_end_sec": (end_idx - 1) * sampling_interval_sec,
                    "target_class": target_class,
                }
                for fname in FEATURE_NAMES:
                    row[fname] = float(extracted.feature_dict[fname])
                feature_rows.append(row)

    raw_df = pd.DataFrame(raw_rows)
    feat_df = pd.DataFrame(feature_rows)

    raw_path = artifacts_dir / "synthetic_telemetry_episodes.csv"
    feat_path = artifacts_dir / "feature_windows_dataset.csv"
    manifest_path = artifacts_dir / "dataset_manifest.json"

    raw_df.to_csv(raw_path, index=False)
    feat_df.to_csv(feat_path, index=False)

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "data_source_type": "SIMULATED",
        "episodes_total": len(episode_meta),
        "episodes_per_scenario": episodes_per_scenario,
        "split_window_counts": feat_df["split"].value_counts().to_dict(),
        "class_distribution": feat_df["target_class"].value_counts().to_dict(),
        "raw_csv": str(raw_path.name),
        "features_csv": str(feat_path.name),
        "note": "Episodes split strictly by episode_id prior to window extraction.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic LPG telemetry dataset.")
    parser.add_argument("--episodes-per-scenario", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--duration-sec", type=int, default=300)
    args = parser.parse_args()

    settings = get_settings()
    manifest = generate_and_save_dataset(
        settings=settings,
        episodes_per_scenario=args.episodes_per_scenario,
        base_seed=args.seed,
        duration_sec=args.duration_sec,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
