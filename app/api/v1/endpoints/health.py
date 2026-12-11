"""Health and readiness probe endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_app_settings, get_db_manager, get_vector_store
from app.api.schemas.health import HealthResponse, ReadinessChecks, ReadinessResponse
from app.core.config import Settings
from app.domain.interfaces.vector_store import VectorStore
from app.infrastructure.persistence.database import DatabaseManager

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
async def health(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )


@router.get("/health/ready", response_model=ReadinessResponse, summary="Readiness check")
async def readiness(
    response: Response,
    db_manager: DatabaseManager = Depends(get_db_manager),
    vector_store: VectorStore = Depends(get_vector_store),
) -> ReadinessResponse:
    db_ok = await db_manager.health_check()
    vs_ok = await vector_store.health_check()
    all_ready = db_ok and vs_ok
    if not all_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if all_ready else "degraded",
        checks=ReadinessChecks(database=db_ok, vector_store=vs_ok),
    )
