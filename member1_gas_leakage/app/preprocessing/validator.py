"""Telemetry validation, UTC sorting, deduplication, and sensor-health checks."""

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from app.config import Settings
from app.schemas.common import VentilationLevel
from app.schemas.telemetry import TelemetryReading


@dataclass(frozen=True)
class PreprocessedTelemetry:
    """Validated and normalized time-series ready for feature extraction and rules."""

    timestamps: list[datetime]
    elapsed_sec: np.ndarray
    raw_ppm: np.ndarray          # NaN where missing or out-of-range invalid
    clean_ppm: np.ndarray        # Interpolated/filled valid series (or all-NaN if none valid)
    temperature_c: np.ndarray
    humidity_pct: np.ndarray
    ventilation_level: VentilationLevel
    expected_interval_sec: float

    # Diagnostic counts
    original_sample_count: int
    sample_count: int
    duplicate_timestamps_removed: int
    valid_ppm_count: int
    missing_ppm_count: int
    negative_ppm_count: int
    out_of_range_ppm_count: int
    saturated_ppm_count: int
    env_invalid_count: int
    missing_or_invalid_ratio: float
    irregular_interval_count: int
    median_interval_sec: float


def preprocess_telemetry(
    readings: list[TelemetryReading],
    ventilation_level: VentilationLevel,
    expected_interval_sec: float,
    settings: Settings,
) -> PreprocessedTelemetry:
    """Sort, deduplicate, bound-check, and clean raw telemetry readings.

    Malformed inputs are caught earlier by Pydantic. Sensor faults (missing,
    negative, NaN, out-of-range, saturated, or irregular intervals) are captured
    explicitly in diagnostic counters without raising HTTP 422 errors.
    """
    original_count = len(readings)

    # Sort chronologically by UTC timestamp and deduplicate keeping last entry
    indexed = sorted(enumerate(readings), key=lambda item: (item[1].timestamp, item[0]))
    dedup_map: dict[datetime, TelemetryReading] = {}
    for _, reading in indexed:
        dedup_map[reading.timestamp] = reading

    sorted_readings = list(dedup_map.values())
    sample_count = len(sorted_readings)
    duplicates_removed = original_count - sample_count

    timestamps = [r.timestamp for r in sorted_readings]
    t0 = timestamps[0]
    elapsed_sec = np.array([(ts - t0).total_seconds() for ts in timestamps], dtype=np.float64)

    # Sampling interval diagnostics
    if sample_count >= 2:
        diffs = np.diff(elapsed_sec)
        median_dt = float(np.median(diffs))
        upper_gap = max(expected_interval_sec * 3.0, 15.0)
        irregular_count = int(np.sum((diffs <= 0.0) | (diffs > upper_gap)))
    else:
        median_dt = float(expected_interval_sec)
        irregular_count = 0

    raw_ppm = np.full(sample_count, np.nan, dtype=np.float64)
    temps = np.full(sample_count, np.nan, dtype=np.float64)
    humids = np.full(sample_count, np.nan, dtype=np.float64)

    missing_ppm = 0
    negative_ppm = 0
    out_of_range_ppm = 0
    saturated_ppm = 0
    env_invalid = 0

    for idx, r in enumerate(sorted_readings):
        val = r.lpg_ppm
        if val is None or not math.isfinite(val):
            missing_ppm += 1
        elif val < settings.min_valid_ppm:
            negative_ppm += 1
            out_of_range_ppm += 1
        elif val > settings.max_valid_ppm:
            out_of_range_ppm += 1
            if val >= settings.saturation_ppm:
                saturated_ppm += 1
        else:
            raw_ppm[idx] = float(val)
            if val >= settings.saturation_ppm:
                saturated_ppm += 1

        if (
            r.temperature_c is None
            or not math.isfinite(r.temperature_c)
            or not (settings.min_temperature_c <= r.temperature_c <= settings.max_temperature_c)
        ):
            env_invalid += 1
        else:
            temps[idx] = float(r.temperature_c)

        if (
            r.humidity_pct is None
            or not math.isfinite(r.humidity_pct)
            or not (settings.min_humidity_pct <= r.humidity_pct <= settings.max_humidity_pct)
        ):
            env_invalid += 1
        else:
            humids[idx] = float(r.humidity_pct)

    valid_ppm_count = int(np.sum(~np.isnan(raw_ppm)))
    invalid_total = sample_count - valid_ppm_count
    missing_or_invalid_ratio = float(invalid_total / sample_count) if sample_count > 0 else 1.0

    # Clean interpolated series for numerical stability in downstream features
    if valid_ppm_count > 0:
        series = pd.Series(raw_ppm)
        clean_ppm = series.interpolate(method="linear").bfill().ffill().to_numpy(dtype=np.float64)
    else:
        clean_ppm = np.full(sample_count, np.nan, dtype=np.float64)

    if np.any(~np.isnan(temps)):
        clean_temps = (
            pd.Series(temps).interpolate(method="linear").bfill().ffill().to_numpy(dtype=np.float64)
        )
    else:
        clean_temps = np.full(sample_count, 25.0, dtype=np.float64)

    if np.any(~np.isnan(humids)):
        clean_humids = (
            pd.Series(humids).interpolate(method="linear").bfill().ffill().to_numpy(dtype=np.float64)
        )
    else:
        clean_humids = np.full(sample_count, 50.0, dtype=np.float64)

    return PreprocessedTelemetry(
        timestamps=timestamps,
        elapsed_sec=elapsed_sec,
        raw_ppm=raw_ppm,
        clean_ppm=clean_ppm,
        temperature_c=clean_temps,
        humidity_pct=clean_humids,
        ventilation_level=ventilation_level,
        expected_interval_sec=expected_interval_sec,
        original_sample_count=original_count,
        sample_count=sample_count,
        duplicate_timestamps_removed=duplicates_removed,
        valid_ppm_count=valid_ppm_count,
        missing_ppm_count=missing_ppm,
        negative_ppm_count=negative_ppm,
        out_of_range_ppm_count=out_of_range_ppm,
        saturated_ppm_count=saturated_ppm,
        env_invalid_count=env_invalid,
        missing_or_invalid_ratio=missing_or_invalid_ratio,
        irregular_interval_count=irregular_count,
        median_interval_sec=median_dt,
    )
