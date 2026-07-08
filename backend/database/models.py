"""SQLAlchemy ORM models."""

from datetime import datetime
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String
from sqlalchemy.sql import func
from backend.database.db_config import Base


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(String(100), index=True)
    step = Column(Integer)
    type = Column(String(20))
    amount = Column(Float)
    name_orig = Column(String(50))
    name_dest = Column(String(50))
    fraud_probability = Column(Float)
    is_fraud = Column(Boolean)
    risk_level = Column(String(20))
    threshold_used = Column(Float)
    model_version = Column(String(20))
    latency_ms = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())


class FraudAlert(Base):
    __tablename__ = "fraud_alerts"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(String(100), index=True)
    fraud_probability = Column(Float)
    risk_level = Column(String(20))
    amount = Column(Float)
    alert_status = Column(String(20), default="pending")
    created_at = Column(DateTime, default=datetime.utcnow, server_default=func.now())
