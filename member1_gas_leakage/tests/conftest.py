"""Shared pytest fixtures for Member 1 tests."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.main import create_app
from app.schemas.telemetry import TelemetryReading


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings pointing to existing artifacts if present, else tmp_path."""
    real_artifacts = PROJECT_ROOT / "artifacts"
    has_bundle = (real_artifacts / "leakage_model_bundle.joblib").exists()
    artifacts_dir = real_artifacts if has_bundle else tmp_path
    return Settings(
        artifacts_dir=artifacts_dir,
        environment="test",
        log_level="WARNING",
    )


@pytest.fixture
def api_client(test_settings: Settings) -> TestClient:
    """FastAPI TestClient initialized with lifespan context."""
    app = create_app(settings=test_settings)
    with TestClient(app) as client:
        yield client


def make_readings(
    ppm_values: list[float | None],
    interval_sec: float = 5.0,
    start_time: datetime | None = None,
    temp_c: float = 26.0,
    humidity_pct: float = 50.0,
) -> list[TelemetryReading]:
    """Helper to build a chronological list of TelemetryReading objects."""
    t0 = start_time or datetime(2026, 12, 8, 5, 30, 0, tzinfo=UTC)
    return [
        TelemetryReading(
            timestamp=t0 + timedelta(seconds=i * interval_sec),
            lpg_ppm=val,
            temperature_c=temp_c,
            humidity_pct=humidity_pct,
        )
        for i, val in enumerate(ppm_values)
    ]
