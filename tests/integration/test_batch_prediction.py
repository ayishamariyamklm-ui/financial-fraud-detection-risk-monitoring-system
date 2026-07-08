"""Integration tests for batch prediction."""

import pytest
import requests

BASE_URL = "http://localhost:8000"


def is_api_running():
    try:
        return requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200
    except:
        return False


pytestmark = pytest.mark.skipif(not is_api_running(), reason="API not running")


class TestBatch:
    def test_small(self, sample_transaction):
        r = requests.post(
            f"{BASE_URL}/predict/batch",
            json={
                "transactions": [sample_transaction, sample_transaction],
                "include_explanations": False,
            },
        )
        assert r.status_code == 200
        d = r.json()
        assert d["total_transactions"] == 2
        assert len(d["predictions"]) == 2

    def test_summary(self, sample_transaction):
        r = requests.post(
            f"{BASE_URL}/predict/batch", json={"transactions": [sample_transaction] * 5}
        )
        d = r.json()
        assert "fraud_count" in d
        assert "average_risk_score" in d
        assert "processing_time_ms" in d

    def test_mixed(self, sample_transaction, fraud_transaction):
        r = requests.post(
            f"{BASE_URL}/predict/batch",
            json={
                "transactions": [
                    sample_transaction,
                    fraud_transaction,
                    sample_transaction,
                ]
            },
        )
        assert r.json()["total_transactions"] == 3

    def test_empty_fails(self):
        r = requests.post(f"{BASE_URL}/predict/batch", json={"transactions": []})
        assert r.status_code == 422

    def test_over_limit(self, sample_transaction):
        r = requests.post(
            f"{BASE_URL}/predict/batch",
            json={"transactions": [sample_transaction] * 1001},
        )
        assert r.status_code == 422
