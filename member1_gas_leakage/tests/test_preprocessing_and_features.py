"""Tests for telemetry preprocessing, timestamp handling, and feature engineering."""

from datetime import UTC, datetime, timedelta

import numpy as np

from app.config import Settings
from app.preprocessing.features import FEATURE_NAMES, extract_window_features
from app.preprocessing.validator import preprocess_telemetry
from app.schemas.common import VentilationLevel
from app.schemas.telemetry import TelemetryReading
from tests.conftest import make_readings


def test_unsorted_and_duplicate_timestamps_handled(test_settings: Settings) -> None:
    """Out-of-order readings are sorted chronologically and duplicates are deduplicated."""
    t0 = datetime(2026, 12, 8, 10, 0, 0, tzinfo=UTC)
    readings = [
        TelemetryReading(timestamp=t0 + timedelta(seconds=10), lpg_ppm=35.0),
        TelemetryReading(timestamp=t0, lpg_ppm=20.0),
        TelemetryReading(timestamp=t0 + timedelta(seconds=5), lpg_ppm=25.0),
        TelemetryReading(timestamp=t0 + timedelta(seconds=5), lpg_ppm=28.0),  # duplicate
    ]
    pre = preprocess_telemetry(
        readings=readings,
        ventilation_level=VentilationLevel.MEDIUM,
        expected_interval_sec=5.0,
        settings=test_settings,
    )
    assert pre.original_sample_count == 4
    assert pre.sample_count == 3
    assert pre.duplicate_timestamps_removed == 1
    assert pre.timestamps == [t0, t0 + timedelta(seconds=5), t0 + timedelta(seconds=10)]
    assert list(pre.clean_ppm) == [20.0, 28.0, 35.0]


def test_missing_and_out_of_range_tracking(test_settings: Settings) -> None:
    """Missing and negative values are counted accurately without crashing."""
    readings = make_readings([22.0, None, -15.0, 28.0, 30.0])
    pre = preprocess_telemetry(
        readings=readings,
        ventilation_level=VentilationLevel.LOW,
        expected_interval_sec=5.0,
        settings=test_settings,
    )
    assert pre.valid_ppm_count == 3
    assert pre.missing_ppm_count == 1
    assert pre.negative_ppm_count == 1
    assert pre.out_of_range_ppm_count == 1
    assert np.isclose(pre.missing_or_invalid_ratio, 0.4)
    assert not np.any(np.isnan(pre.clean_ppm))


def test_feature_calculations_on_linear_ramp(test_settings: Settings) -> None:
    """Linear ramp should yield exact expected slope, consecutive rising, and zero NaNs."""
    # +10 ppm every 5 seconds => slope = 2.0 ppm/sec
    readings = make_readings([100.0, 110.0, 120.0, 130.0, 140.0, 150.0], interval_sec=5.0)
    pre = preprocess_telemetry(
        readings=readings,
        ventilation_level=VentilationLevel.MEDIUM,
        expected_interval_sec=5.0,
        settings=test_settings,
    )
    feats = extract_window_features(pre, test_settings)

    assert len(feats.feature_vector) == len(FEATURE_NAMES)
    assert np.all(np.isfinite(feats.feature_vector))
    assert np.isclose(feats.short.slope_ppm_per_sec, 2.0, atol=1e-4)
    assert np.isclose(feats.short.acceleration_ppm_per_sec2, 0.0, atol=1e-4)
    assert feats.short.current_ppm == 150.0
    assert feats.short.min_ppm == 100.0
    assert feats.short.max_ppm == 150.0
    assert feats.short.consecutive_rising_samples == 5
    assert feats.short.cumulative_area_above_baseline > 0.0


def test_insufficient_single_sample_edge_case(test_settings: Settings) -> None:
    """Single sample must produce finite features without division by zero."""
    readings = make_readings([30.0])
    pre = preprocess_telemetry(
        readings=readings,
        ventilation_level=VentilationLevel.HIGH,
        expected_interval_sec=5.0,
        settings=test_settings,
    )
    feats = extract_window_features(pre, test_settings)
    assert np.all(np.isfinite(feats.feature_vector))
    assert feats.short.slope_ppm_per_sec == 0.0
    assert feats.short.rolling_std == 0.0
