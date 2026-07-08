"""Monitoring schemas."""

from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    model_type: str
    trained_at: Optional[str] = None
    feature_count: Optional[int] = None
    features: Optional[List[str]] = None
    performance: Optional[Dict[str, float]] = None
    threshold: float


class MetricsResponse(BaseModel):
    total_predictions: int
    fraud_predictions: int
    normal_predictions: int
    average_latency_ms: float
    fraud_detection_rate: float
    uptime_seconds: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SystemStatusResponse(BaseModel):
    api_status: str
    model_status: str
    database_status: str
    redis_status: str
    active_alerts: int = 0
