"""Health check endpoints."""

import time
from fastapi import APIRouter
from backend.core.config import settings
from backend.database.db_config import check_db_connection
from backend.schemas.response_schema import HealthResponse
from backend.services.model_loader import model_loader

router = APIRouter(prefix="/health", tags=["Health"])
_START = time.time()


@router.get("", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy",
        version=settings.version,
        environment=settings.environment,
        model_loaded=model_loader.is_loaded,
        uptime_seconds=round(time.time() - _START, 2),
    )


@router.get("/live")
async def live():
    return {"status": "alive"}


@router.get("/ready")
async def ready():
    return {
        "status": "ready",
        "checks": {"model": model_loader.is_loaded, "database": check_db_connection()},
    }
