"""FastAPI application factory and lifespan initialization for Member 1."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_v1_router
from app.config import Settings, get_settings
from app.detection.ml_inference import LeakageMLPredictor
from app.detection.service import LeakageDetectionService
from app.logging_config import configure_logging
from app.simulator.session_store import SimulationSessionStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize models, detection service, and simulation session store on startup."""
    settings: Settings = app.state.settings
    configure_logging(settings.log_level)

    predictor = LeakageMLPredictor(
        bundle_path=settings.model_bundle_path,
        metadata_path=settings.model_metadata_path,
    )
    app.state.predictor = predictor
    app.state.detection_service = LeakageDetectionService(settings=settings, predictor=predictor)
    app.state.session_store = SimulationSessionStore(max_sessions=settings.max_active_sessions)

    logger.info(
        "Member 1 service started (models_loaded=%s, version=%s)",
        predictor.models_loaded,
        predictor.model_version,
    )
    yield
    logger.info("Member 1 service shutting down")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Member 1 Gas Leakage Detection & Software Simulation Microservice for the "
            "AI-Enabled Predictive LPG Cylinder Health Monitoring and Gas Leakage Risk "
            "Assessment System."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_v1_router, prefix=resolved_settings.api_v1_prefix)
    return app


app = create_app()
