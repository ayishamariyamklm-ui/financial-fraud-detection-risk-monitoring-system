"""Monitoring endpoints."""

import time
from fastapi import APIRouter
from backend.core.config import settings
from backend.database.db_config import check_db_connection
from backend.schemas.monitoring_schema import MetricsResponse, SystemStatusResponse
from backend.services.model_loader import model_loader

router = APIRouter(prefix="/monitoring", tags=["Monitoring"])
_START = time.time()
_metrics = {"total": 0, "fraud": 0, "normal": 0, "latency": 0.0}


@router.get("/metrics", response_model=MetricsResponse)
async def metrics():
    total = _metrics["total"]
    return MetricsResponse(
        total_predictions=total,
        fraud_predictions=_metrics["fraud"],
        normal_predictions=_metrics["normal"],
        average_latency_ms=_metrics["latency"] / total if total > 0 else 0,
        fraud_detection_rate=_metrics["fraud"] / total if total > 0 else 0,
        uptime_seconds=round(time.time() - _START, 2),
    )


@router.get("/status", response_model=SystemStatusResponse)
async def status():
    return SystemStatusResponse(
        api_status="healthy",
        model_status="loaded" if model_loader.is_loaded else "not_loaded",
        database_status="connected" if check_db_connection() else "disconnected",
        redis_status="not_checked",
    )


@router.get("/config")
async def config():
    return {
        "project": settings.project_name,
        "version": settings.version,
        "environment": settings.environment,
        "risk_thresholds": {
            "low": settings.low_risk_threshold,
            "medium": settings.medium_risk_threshold,
            "high": settings.high_risk_threshold,
            "critical": settings.critical_risk_threshold,
        },
    }
