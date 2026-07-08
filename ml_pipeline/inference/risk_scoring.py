"""Risk scoring and classification for fraud detection."""

import json
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
THRESHOLD_PATH = PROJECT_ROOT / "models" / "threshold_config.json"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


DEFAULT_THRESHOLDS = {"low_risk": 0.3, "medium_risk": 0.5, "high_risk": 0.7, "critical_risk": 0.9}

RECOMMENDATIONS: Dict[RiskLevel, Dict[str, Any]] = {
    RiskLevel.LOW: {"action": "APPROVE", "icon": "✅", "message": "Transaction appears legitimate.", "color": "#28a745"},
    RiskLevel.MEDIUM: {"action": "REVIEW", "icon": "⚠️", "message": "Additional verification recommended.", "color": "#ffc107"},
    RiskLevel.HIGH: {"action": "HOLD", "icon": "🚨", "message": "Manual review required.", "color": "#fd7e14"},
    RiskLevel.CRITICAL: {"action": "BLOCK", "icon": "🛑", "message": "Block and investigate immediately.", "color": "#dc3545"},
}


class RiskScorer:
    """Risk scoring engine."""

    def __init__(self, thresholds: Optional[Dict[str, float]] = None, auto_load: bool = True):
        self.thresholds = DEFAULT_THRESHOLDS.copy()
        if auto_load:
            self._load_config()
        if thresholds:
            self.thresholds.update(thresholds)

    def _load_config(self) -> None:
        if not THRESHOLD_PATH.exists():
            return
        try:
            with open(THRESHOLD_PATH, "r") as f:
                config = json.load(f)
            bands = config.get("risk_bands", {})
            for level in ["low", "medium", "high", "critical"]:
                if level in bands and isinstance(bands[level], list):
                    self.thresholds[f"{level}_risk"] = bands[level][1]
        except Exception:
            pass

    def calculate_risk_score(self, probability: float) -> float:
        if not 0 <= probability <= 1:
            raise ValueError(f"Probability must be 0-1, got {probability}")
        return round(probability * 100, 2)

    def get_risk_level(self, probability: float) -> RiskLevel:
        if probability >= self.thresholds["critical_risk"]:
            return RiskLevel.CRITICAL
        elif probability >= self.thresholds["high_risk"]:
            return RiskLevel.HIGH
        elif probability >= self.thresholds["medium_risk"]:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def get_recommendation(self, probability: float) -> Dict[str, Any]:
        level = self.get_risk_level(probability)
        rec = RECOMMENDATIONS[level].copy()
        rec.update({"risk_level": level.value, "probability": round(probability, 4), "risk_score": self.calculate_risk_score(probability)})
        return rec

    def score_transaction(self, probability: float, amount: Optional[float] = None) -> Dict[str, Any]:
        risk_score = self.calculate_risk_score(probability)
        level = self.get_risk_level(probability)
        rec = RECOMMENDATIONS[level]

        result = {
            "probability": round(probability, 4),
            "risk_score": risk_score,
            "risk_level": level.value,
            "action": rec["action"],
            "icon": rec["icon"],
            "message": rec["message"],
            "color": rec["color"],
            "thresholds": self.thresholds,
        }

        if amount is not None:
            result["amount"] = amount
            result["amount_flags"] = {
                "very_large": amount > 100_000,
                "large": amount > 10_000,
                "large_with_risk": amount > 50_000 and probability > 0.5,
                "extreme_risk": amount > 100_000 and probability > 0.7,
            }

        return result

    def batch_score(self, probabilities: list, amounts: Optional[list] = None) -> list:
        return [
            self.score_transaction(p, amounts[i] if amounts else None)
            for i, p in enumerate(probabilities)
        ]


_scorer: Optional[RiskScorer] = None


def get_scorer() -> RiskScorer:
    global _scorer
    if _scorer is None:
        _scorer = RiskScorer()
    return _scorer


def calculate_risk_score(probability: float) -> float:
    return get_scorer().calculate_risk_score(probability)


def get_risk_level(probability: float) -> RiskLevel:
    return get_scorer().get_risk_level(probability)


def get_recommendation(probability: float) -> Dict[str, Any]:
    return get_scorer().get_recommendation(probability)


def score_transaction(probability: float, amount: Optional[float] = None) -> Dict[str, Any]:
    return get_scorer().score_transaction(probability, amount)


if __name__ == "__main__":
    print("🧪 Testing Risk Scorer\n")

    scorer = RiskScorer()
    tests = [(0.05, 500), (0.35, 2000), (0.65, 15000), (0.92, 200000)]

    print(f"{'Prob':<8} {'Amount':<12} {'Level':<10} {'Score':<8} {'Action':<10}")
    print("-" * 55)

    for prob, amount in tests:
        r = scorer.score_transaction(prob, amount)
        print(f"{prob:<8.2f} ${amount:<11,} {r['risk_level']:<10} {r['risk_score']:<8.1f} {r['icon']} {r['action']}")
