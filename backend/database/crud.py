"""CRUD operations."""

from datetime import datetime, timedelta
from typing import Dict, List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import func
from backend.database.models import FraudAlert, PredictionLog


def create_prediction_log(db: Session, **kwargs) -> Optional[PredictionLog]:
    try:
        log = PredictionLog(**kwargs)
        db.add(log)
        db.commit()
        db.refresh(log)
        return log
    except Exception:
        db.rollback()
        return None


def get_recent_predictions(db: Session, limit: int = 100) -> List[PredictionLog]:
    return (
        db.query(PredictionLog)
        .order_by(PredictionLog.created_at.desc())
        .limit(limit)
        .all()
    )


def get_prediction_stats(db: Session, hours: int = 24) -> Dict:
    cutoff = datetime.utcnow() - timedelta(hours=hours)
    total = db.query(PredictionLog).filter(PredictionLog.created_at >= cutoff).count()
    fraud = (
        db.query(PredictionLog)
        .filter(PredictionLog.created_at >= cutoff, PredictionLog.is_fraud == True)
        .count()
    )
    return {
        "total": total,
        "fraud": fraud,
        "normal": total - fraud,
        "fraud_rate": fraud / total if total > 0 else 0,
    }
