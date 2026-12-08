"""Health check response schema."""

from pydantic import BaseModel, ConfigDict

from app.schemas.common import UTCDatetime


class HealthResponse(BaseModel):
    """Service readiness and model status payload."""

    model_config = ConfigDict(extra="forbid")

    status: str
    service_name: str
    version: str
    environment: str
    models_loaded: bool
    model_version: str
    timestamp: UTCDatetime
    calibration_notice: str
