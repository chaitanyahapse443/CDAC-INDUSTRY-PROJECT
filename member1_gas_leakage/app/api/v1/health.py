"""Health endpoint for Member 1 service readiness checks."""

from datetime import UTC, datetime

from fastapi import APIRouter, Request

from app.config import Settings
from app.detection.ml_inference import LeakageMLPredictor
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health and model readiness check",
)
def get_health(request: Request) -> HealthResponse:
    """Return service health, loaded ML model status, and calibration notice."""
    settings: Settings = request.app.state.settings
    predictor: LeakageMLPredictor = request.app.state.predictor

    return HealthResponse(
        status="ok",
        service_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        models_loaded=predictor.models_loaded,
        model_version=predictor.model_version,
        timestamp=datetime.now(UTC),
        calibration_notice=(
            "Thresholds are uncalibrated simulation defaults; real-world deployment requires "
            "hardware sensor calibration and standards validation."
        ),
    )
