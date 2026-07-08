"""Generic response schemas."""

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


class BaseResponse(BaseModel):
    success: bool = True
    message: str = "Success"
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseResponse):
    status: str = "healthy"
    version: str
    environment: str
    model_loaded: bool
    database_connected: Optional[bool] = None
    uptime_seconds: Optional[float] = None


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    message: str
    path: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
