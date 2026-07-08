"""Unit tests for risk scoring."""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))

from ml_pipeline.inference.risk_scoring import RiskLevel, RiskScorer, calculate_risk_score, get_risk_level, get_recommendation


class TestRiskScore:
    def test_zero(self):
        assert RiskScorer(auto_load=False).calculate_risk_score(0.0) == 0.0

    def test_full(self):
        assert RiskScorer(auto_load=False).calculate_risk_score(1.0) == 100.0

    def test_half(self):
        assert RiskScorer(auto_load=False).calculate_risk_score(0.5) == 50.0

    def test_rounded(self):
        assert RiskScorer(auto_load=False).calculate_risk_score(0.12345) == 12.35

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            RiskScorer(auto_load=False).calculate_risk_score(-0.1)

    def test_over_one_raises(self):
        with pytest.raises(ValueError):
            RiskScorer(auto_load=False).calculate_risk_score(1.5)


class TestRiskLevel:
    @pytest.mark.parametrize("prob,level", [
        (0.00, RiskLevel.LOW), (0.15, RiskLevel.LOW), (0.29, RiskLevel.LOW),
        (0.30, RiskLevel.MEDIUM), (0.45, RiskLevel.MEDIUM), (0.49, RiskLevel.MEDIUM),
        (0.50, RiskLevel.HIGH), (0.65, RiskLevel.HIGH), (0.89, RiskLevel.HIGH),
        (0.90, RiskLevel.CRITICAL), (0.95, RiskLevel.CRITICAL), (1.00, RiskLevel.CRITICAL),
    ])
    def test_boundaries(self, prob, level):
        assert RiskScorer(auto_load=False).get_risk_level(prob) == level


class TestRecommendations:
    def test_low(self):
        r = RiskScorer(auto_load=False).get_recommendation(0.1)
        assert r["action"] == "APPROVE"

    def test_medium(self):
        r = RiskScorer(auto_load=False).get_recommendation(0.4)
        assert r["action"] == "REVIEW"

    def test_high(self):
        r = RiskScorer(auto_load=False).get_recommendation(0.6)
        assert r["action"] == "HOLD"

    def test_critical(self):
        r = RiskScorer(auto_load=False).get_recommendation(0.95)
        assert r["action"] == "BLOCK"


class TestScoring:
    def test_basic(self):
        r = RiskScorer(auto_load=False).score_transaction(0.75)
        assert r["risk_level"] == "HIGH"
        assert r["action"] == "HOLD"

    def test_with_amount(self):
        r = RiskScorer(auto_load=False).score_transaction(0.8, amount=150000)
        assert r["amount_flags"]["very_large"] is True

    def test_batch(self):
        results = RiskScorer(auto_load=False).batch_score([0.1, 0.4, 0.7, 0.95])
        assert len(results) == 4
        assert results[0]["risk_level"] == "LOW"
        assert results[3]["risk_level"] == "CRITICAL"


class TestConvenience:
    def test_calc(self):
        assert calculate_risk_score(0.5) == 50.0

    def test_level(self):
        assert get_risk_level(0.1) == RiskLevel.LOW

    def test_rec(self):
        assert "action" in get_recommendation(0.75)
