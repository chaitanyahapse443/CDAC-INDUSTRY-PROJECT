"""Centralized configuration for Member 1 Gas Leakage Detection Service.

Note on safety thresholds:
All concentration, slope, and bounds thresholds defined here are configurable
reference defaults for software-simulated telemetry and uncalibrated testing.
Before connecting physical LPG sensors in a real environment, thresholds must
be calibrated against the specific sensor datasheet, enclosure geometry, and
applicable gas-safety standards.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Member 1 - LPG Gas Leakage Detection Service"
    app_version: str = "1.0.0"
    api_v1_prefix: str = "/api/v1"
    environment: str = "development"
    log_level: str = "INFO"

    # Paths
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")
    model_bundle_filename: str = "leakage_model_bundle.joblib"
    model_metadata_filename: str = "leakage_model_metadata.json"

    # Sliding window and validation settings
    short_window_sec: int = Field(default=30, ge=5)
    medium_window_sec: int = Field(default=180, ge=15)
    min_samples_for_analysis: int = Field(default=4, ge=2)
    max_invalid_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    min_valid_ppm: float = 0.0
    max_valid_ppm: float = 25000.0
    saturation_ppm: float = 20000.0
    min_temperature_c: float = -40.0
    max_temperature_c: float = 85.0
    min_humidity_pct: float = 0.0
    max_humidity_pct: float = 100.0
    default_baseline_ppm: float = 25.0

    # Deterministic safety rule thresholds (uncalibrated simulation defaults)
    early_warning_ppm: float = 200.0
    elevated_warning_ppm: float = 500.0
    high_ppm_threshold: float = 1000.0
    critical_ppm_threshold: float = 2500.0
    sustained_rise_slope_ppm_per_sec: float = 0.8
    rapid_rise_slope_ppm_per_sec: float = 8.0
    min_consecutive_rising_samples: int = 4
    flatline_std_epsilon: float = 0.05
    min_flatline_samples: int = 5

    # Hybrid fusion & adaptive persistence settings
    anomaly_flag_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    min_confidence_for_ml_override: float = Field(default=0.55, ge=0.0, le=1.0)
    adaptive_persistence_enabled: bool = Field(
        default=True,
        description=(
            "When enabled, gentle steady rises use non_critical_warning_persistence_samples "
            "while sharp sub-elevated surges require spike_surge_persistence_samples."
        ),
    )
    non_critical_warning_persistence_samples: int = Field(
        default=3,
        ge=1,
        le=20,
        description=(
            "Elevated rising samples required before confirming a gentle non-critical leak "
            "warning. Never delays deterministic critical overrides."
        ),
    )
    spike_surge_persistence_samples: int = Field(
        default=4,
        ge=1,
        le=20,
        description=(
            "Elevated rising samples required for sharp sub-elevated-threshold surges "
            "(slope >= rapid_rise_slope_ppm_per_sec and current_ppm < elevated_warning_ppm) "
            "to reject brief ambient puffs without delaying critical bursts."
        ),
    )
    elevated_step_min_delta_ppm: float = Field(default=3.0, ge=0.0)
    elevated_baseline_margin_ppm: float = Field(default=12.0, ge=0.0)
    spike_recovery_slope_threshold: float = -0.3
    spike_recovery_ratio_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    max_active_sessions: int = Field(default=100, ge=1)

    @property
    def resolved_artifacts_dir(self) -> Path:
        """Return absolute path to the model artifacts directory."""
        if self.artifacts_dir.is_absolute():
            return self.artifacts_dir
        return (PROJECT_ROOT / self.artifacts_dir).resolve()

    @property
    def model_bundle_path(self) -> Path:
        """Full path to the serialized model bundle."""
        return self.resolved_artifacts_dir / self.model_bundle_filename

    @property
    def model_metadata_path(self) -> Path:
        """Full path to the model metadata JSON."""
        return self.resolved_artifacts_dir / self.model_metadata_filename


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
