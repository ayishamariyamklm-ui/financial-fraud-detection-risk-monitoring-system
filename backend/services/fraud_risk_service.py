"""Fraud risk scoring service."""

from backend.core.config import settings
from backend.schemas.prediction_schema import RiskLevel


class FraudRiskService:
    @staticmethod
    def calculate_risk_score(probability: float) -> float:
        return round(probability * 100, 2)

    @staticmethod
    def get_risk_level(probability: float) -> RiskLevel:
        if probability >= settings.critical_risk_threshold:
            return RiskLevel.CRITICAL
        if probability >= settings.high_risk_threshold:
            return RiskLevel.HIGH
        if probability >= settings.medium_risk_threshold:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    @staticmethod
    def get_recommendation(probability: float) -> str:
        level = FraudRiskService.get_risk_level(probability)
        recs = {
            RiskLevel.LOW: "✅ APPROVE - Transaction appears legitimate.",
            RiskLevel.MEDIUM: "⚠️ REVIEW - Additional verification recommended.",
            RiskLevel.HIGH: "🚨 HOLD - Manual review required.",
            RiskLevel.CRITICAL: "🛑 BLOCK - Reject and investigate.",
        }
        return recs.get(level, "REVIEW")
