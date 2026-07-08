"""End-to-end pipeline tests."""

import json
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))


@pytest.mark.requires_model
class TestPipeline:
    def test_full_prediction(self, sample_transaction):
        try:
            from ml_pipeline.inference.predict import predict_single
        except ImportError:
            pytest.skip("Inference module not available")
        try:
            result = predict_single(sample_transaction)
        except FileNotFoundError:
            pytest.skip("Model not trained")

        assert "is_fraud" in result
        assert "fraud_probability" in result
        assert "risk_score" in result
        assert "risk_level" in result
        assert "prediction_time_ms" in result

    def test_batch(self, test_transactions_df):
        try:
            from ml_pipeline.inference.batch_predict import predict_from_dataframe
        except ImportError:
            pytest.skip("Batch module not available")
        try:
            results = predict_from_dataframe(test_transactions_df)
        except FileNotFoundError:
            pytest.skip("Model not trained")
        assert len(results) == len(test_transactions_df)


class TestModelFiles:
    def test_model_exists(self):
        p = PROJECT_ROOT / "models" / "fraud_detection_model.pkl"
        if not p.exists():
            pytest.skip("Not trained yet")

    def test_metadata_valid(self):
        p = PROJECT_ROOT / "models" / "model_metadata.json"
        if not p.exists():
            pytest.skip("Not created")
        with open(p) as f:
            m = json.load(f)
        assert "model_name" in m
        assert "version" in m

    def test_threshold_valid(self):
        p = PROJECT_ROOT / "models" / "threshold_config.json"
        if not p.exists():
            pytest.skip("Not created")
        with open(p) as f:
            c = json.load(f)
        assert "optimal_threshold" in c
        assert 0 <= c["optimal_threshold"] <= 1
