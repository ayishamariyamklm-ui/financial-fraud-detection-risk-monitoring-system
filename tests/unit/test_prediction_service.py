"""Unit tests for prediction service."""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
candidate_paths = [
    PROJECT_ROOT / "ml_pipeline" / "src",
    PROJECT_ROOT / "ml_pipeline",
    PROJECT_ROOT / "src",
    PROJECT_ROOT,
]
for path in candidate_paths:
    if path.exists():
        sys.path.insert(0, str(path))


@pytest.mark.requires_model
class TestFraudPredictor:
    @pytest.fixture(scope="class")
    def predictor(self):
        from ml_pipeline.inference.predict import FraudPredictor
        try: return FraudPredictor()
        except FileNotFoundError: pytest.skip("Model not found")

    def test_loads(self, predictor):
        assert predictor.model is not None

    def test_predict_normal(self, predictor, sample_transaction):
        result = predictor.predict(sample_transaction)
        assert "is_fraud" in result
        assert "fraud_probability" in result
        assert 0 <= result["fraud_probability"] <= 1
        assert 0 <= result["risk_score"] <= 100

    def test_predict_fraud(self, predictor, fraud_transaction):
        result = predictor.predict(fraud_transaction)
        assert isinstance(result["is_fraud"], bool)
        assert "recommendation" in result


class TestValidation:
    @pytest.fixture(scope="class")
    def predictor_class(self):
        from ml_pipeline.inference.predict import FraudPredictor
        return FraudPredictor

    def test_valid(self, predictor_class, sample_transaction):
        result = predictor_class.validate_transaction(sample_transaction.copy())
        assert result["type"] == "PAYMENT"

    def test_missing_fields(self, predictor_class):
        with pytest.raises(ValueError, match="Missing"):
            predictor_class.validate_transaction({"step": 1, "type": "PAYMENT"})

    def test_invalid_type(self, predictor_class, sample_transaction):
        tx = sample_transaction.copy()
        tx["type"] = "INVALID"
        with pytest.raises(ValueError, match="Invalid"):
            predictor_class.validate_transaction(tx)

    def test_negative_amount(self, predictor_class, sample_transaction):
        tx = sample_transaction.copy()
        tx["amount"] = -100
        with pytest.raises(ValueError, match="Negative"):
            predictor_class.validate_transaction(tx)
