"""Sliding-window time-series feature engineering for gas leakage detection."""

from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.preprocessing.validator import PreprocessedTelemetry
from app.schemas.common import VentilationLevel

VENTILATION_ENCODING: dict[VentilationLevel, float] = {
    VentilationLevel.LOW: 0.0,
    VentilationLevel.MEDIUM: 1.0,
    VentilationLevel.HIGH: 2.0,
}

_WINDOW_FEATURE_SUFFIXES: tuple[str, ...] = (
    "current_ppm",
    "mean_ppm",
    "max_ppm",
    "min_ppm",
    "baseline_delta_ppm",
    "drop_from_peak_ppm",
    "peak_recovery_ratio",
    "slope_ppm_per_sec",
    "recent_slope_ppm_per_sec",
    "acceleration_ppm_per_sec2",
    "peak_to_mean_ratio",
    "fraction_above_early_warning",
    "fraction_above_elevated_warning",
    "consecutive_rising_samples",
    "cumulative_area_above_baseline",
    "rolling_variance",
    "rolling_std",
    "missing_or_invalid_ratio",
)

FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"short_{name}" for name in _WINDOW_FEATURE_SUFFIXES)
    + tuple(f"medium_{name}" for name in _WINDOW_FEATURE_SUFFIXES)
    + (
        "temperature_c_mean",
        "humidity_pct_mean",
        "ventilation_encoded",
        "total_sample_count",
    )
)


@dataclass(frozen=True)
class WindowMetrics:
    """Computed statistical, dynamic, persistence, and sensor-health features for one window."""

    sample_count: int
    valid_count: int
    current_ppm: float
    mean_ppm: float
    max_ppm: float
    min_ppm: float
    baseline_delta_ppm: float
    drop_from_peak_ppm: float
    peak_recovery_ratio: float
    slope_ppm_per_sec: float
    recent_slope_ppm_per_sec: float
    acceleration_ppm_per_sec2: float
    peak_to_mean_ratio: float
    fraction_above_early_warning: float
    fraction_above_elevated_warning: float
    consecutive_rising_samples: int
    consecutive_elevated_rising_samples: int
    cumulative_area_above_baseline: float
    rolling_variance: float
    rolling_std: float
    missing_or_invalid_ratio: float


@dataclass(frozen=True)
class ExtractedFeatures:
    """Complete multi-window feature representation for rules and ML inference."""

    short: WindowMetrics
    medium: WindowMetrics
    temperature_c_mean: float
    humidity_pct_mean: float
    ventilation_encoded: float
    total_sample_count: int
    feature_dict: dict[str, float]
    feature_vector: np.ndarray


def _compute_slope(times: np.ndarray, values: np.ndarray) -> float:
    """Compute linear regression slope (ppm/sec) with numerical edge-case guards."""
    if len(times) < 2:
        return 0.0
    t = times - times[0]
    t_span = float(t[-1] - t[0])
    if t_span <= 1e-9:
        return 0.0
    t_mean = float(np.mean(t))
    v_mean = float(np.mean(values))
    denom = float(np.sum((t - t_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    numer = float(np.sum((t - t_mean) * (values - v_mean)))
    return numer / denom


def _compute_acceleration(times: np.ndarray, values: np.ndarray) -> float:
    """Estimate second derivative (ppm/sec^2) via half-window slope difference."""
    n = len(times)
    if n < 4:
        return 0.0
    mid = n // 2
    slope_first = _compute_slope(times[:mid], values[:mid])
    slope_second = _compute_slope(times[mid:], values[mid:])
    t_mid_first = float(np.mean(times[:mid]))
    t_mid_second = float(np.mean(times[mid:]))
    dt_mid = t_mid_second - t_mid_first
    if dt_mid <= 1e-9:
        return 0.0
    return (slope_second - slope_first) / dt_mid


def _compute_consecutive_rising(values: np.ndarray, min_step_delta: float = 0.5) -> int:
    """Count trailing consecutive samples showing a meaningful concentration increase."""
    if len(values) < 2:
        return 0
    count = 0
    for i in range(len(values) - 1, 0, -1):
        if values[i] - values[i - 1] > min_step_delta:
            count += 1
        else:
            break
    return count


def _compute_consecutive_elevated_rising(
    values: np.ndarray,
    baseline_ppm: float,
    min_step_delta: float,
    baseline_margin: float,
) -> int:
    """Count trailing consecutive rising steps above baseline noise floor."""
    if len(values) < 2:
        return 0
    threshold = baseline_ppm + baseline_margin
    count = 0
    for i in range(len(values) - 1, 0, -1):
        if values[i] - values[i - 1] > min_step_delta and values[i] > threshold:
            count += 1
        else:
            break
    return count


def _compute_window_metrics(
    times: np.ndarray,
    raw_ppm: np.ndarray,
    clean_ppm: np.ndarray,
    baseline_ppm: float,
    settings: Settings,
) -> WindowMetrics:
    """Compute all required features over a single time window slice."""
    n = len(times)
    if n == 0 or np.all(np.isnan(clean_ppm)):
        return WindowMetrics(
            sample_count=n,
            valid_count=0,
            current_ppm=0.0,
            mean_ppm=0.0,
            max_ppm=0.0,
            min_ppm=0.0,
            baseline_delta_ppm=0.0,
            drop_from_peak_ppm=0.0,
            peak_recovery_ratio=0.0,
            slope_ppm_per_sec=0.0,
            recent_slope_ppm_per_sec=0.0,
            acceleration_ppm_per_sec2=0.0,
            peak_to_mean_ratio=1.0,
            fraction_above_early_warning=0.0,
            fraction_above_elevated_warning=0.0,
            consecutive_rising_samples=0,
            consecutive_elevated_rising_samples=0,
            cumulative_area_above_baseline=0.0,
            rolling_variance=0.0,
            rolling_std=0.0,
            missing_or_invalid_ratio=1.0,
        )

    valid_mask = ~np.isnan(raw_ppm)
    valid_count = int(np.sum(valid_mask))
    missing_ratio = float((n - valid_count) / n)

    current_ppm = float(clean_ppm[-1])
    mean_ppm = float(np.mean(clean_ppm))
    max_ppm = float(np.max(clean_ppm))
    min_ppm = float(np.min(clean_ppm))
    baseline_delta = float(current_ppm - baseline_ppm)
    drop_from_peak = float(max(0.0, max_ppm - current_ppm))
    peak_recovery = float(drop_from_peak / max(max_ppm - min_ppm, 1.0))

    slope = _compute_slope(times, clean_ppm)
    recent_k = min(4, n)
    recent_slope = _compute_slope(times[-recent_k:], clean_ppm[-recent_k:])
    accel = _compute_acceleration(times, clean_ppm)
    peak_to_mean = float(max_ppm / max(mean_ppm, 1e-6))

    frac_early = float(np.mean(clean_ppm >= settings.early_warning_ppm))
    frac_elevated = float(np.mean(clean_ppm >= settings.elevated_warning_ppm))
    consec_rising = _compute_consecutive_rising(clean_ppm)
    consec_elev_rising = _compute_consecutive_elevated_rising(
        clean_ppm,
        baseline_ppm=baseline_ppm,
        min_step_delta=settings.elevated_step_min_delta_ppm,
        baseline_margin=settings.elevated_baseline_margin_ppm,
    )

    excess = np.maximum(0.0, clean_ppm - baseline_ppm)
    auc = float(np.trapezoid(excess, times)) if n >= 2 else 0.0

    # Compute variance/std on actual valid samples when >=2 exist to preserve true flatline signal
    if valid_count >= 2:
        valid_vals = raw_ppm[valid_mask]
        variance = float(np.var(valid_vals))
        std = float(np.std(valid_vals))
    else:
        variance = float(np.var(clean_ppm))
        std = float(np.std(clean_ppm))

    return WindowMetrics(
        sample_count=n,
        valid_count=valid_count,
        current_ppm=current_ppm,
        mean_ppm=mean_ppm,
        max_ppm=max_ppm,
        min_ppm=min_ppm,
        baseline_delta_ppm=baseline_delta,
        drop_from_peak_ppm=drop_from_peak,
        peak_recovery_ratio=peak_recovery,
        slope_ppm_per_sec=slope,
        recent_slope_ppm_per_sec=recent_slope,
        acceleration_ppm_per_sec2=accel,
        peak_to_mean_ratio=peak_to_mean,
        fraction_above_early_warning=frac_early,
        fraction_above_elevated_warning=frac_elevated,
        consecutive_rising_samples=consec_rising,
        consecutive_elevated_rising_samples=consec_elev_rising,
        cumulative_area_above_baseline=auc,
        rolling_variance=variance,
        rolling_std=std,
        missing_or_invalid_ratio=missing_ratio,
    )


def extract_window_features(
    preprocessed: PreprocessedTelemetry,
    settings: Settings,
) -> ExtractedFeatures:
    """Extract short-window, medium-window, and contextual features from preprocessed data."""
    t_end = float(preprocessed.elapsed_sec[-1])
    short_mask = preprocessed.elapsed_sec >= (t_end - settings.short_window_sec)
    medium_mask = preprocessed.elapsed_sec >= (t_end - settings.medium_window_sec)

    # Estimate ambient baseline conservatively from the lower quantile of valid medium-window values
    med_clean = preprocessed.clean_ppm[medium_mask]
    if len(med_clean) > 0 and not np.all(np.isnan(med_clean)):
        baseline_ppm = float(
            min(np.percentile(med_clean, 15), settings.default_baseline_ppm * 2.0)
        )
    else:
        baseline_ppm = settings.default_baseline_ppm

    short_metrics = _compute_window_metrics(
        times=preprocessed.elapsed_sec[short_mask],
        raw_ppm=preprocessed.raw_ppm[short_mask],
        clean_ppm=preprocessed.clean_ppm[short_mask],
        baseline_ppm=baseline_ppm,
        settings=settings,
    )
    medium_metrics = _compute_window_metrics(
        times=preprocessed.elapsed_sec[medium_mask],
        raw_ppm=preprocessed.raw_ppm[medium_mask],
        clean_ppm=preprocessed.clean_ppm[medium_mask],
        baseline_ppm=baseline_ppm,
        settings=settings,
    )

    temp_mean = float(np.mean(preprocessed.temperature_c[medium_mask]))
    humid_mean = float(np.mean(preprocessed.humidity_pct[medium_mask]))
    vent_enc = VENTILATION_ENCODING[preprocessed.ventilation_level]

    feature_dict: dict[str, float] = {}
    for prefix, metrics in (("short", short_metrics), ("medium", medium_metrics)):
        for suffix in _WINDOW_FEATURE_SUFFIXES:
            feature_dict[f"{prefix}_{suffix}"] = float(getattr(metrics, suffix))

    feature_dict["temperature_c_mean"] = temp_mean
    feature_dict["humidity_pct_mean"] = humid_mean
    feature_dict["ventilation_encoded"] = vent_enc
    feature_dict["total_sample_count"] = float(preprocessed.sample_count)

    feature_vector = np.array(
        [feature_dict[name] for name in FEATURE_NAMES],
        dtype=np.float64,
    )
    feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

    return ExtractedFeatures(
        short=short_metrics,
        medium=medium_metrics,
        temperature_c_mean=temp_mean,
        humidity_pct_mean=humid_mean,
        ventilation_encoded=vent_enc,
        total_sample_count=preprocessed.sample_count,
        feature_dict=feature_dict,
        feature_vector=feature_vector,
    )
