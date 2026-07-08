"""Integration tests for API endpoints."""

import pytest
import requests

BASE_URL = "http://localhost:8000"


def is_api_running():
    try:
        return requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200
    except:
        return False


pytestmark = pytest.mark.skipif(not is_api_running(), reason="API not running")


class TestHealth:
    def test_root(self):
        r = requests.get(f"{BASE_URL}/")
        assert r.status_code == 200
        assert "name" in r.json()

    def test_health(self):
        r = requests.get(f"{BASE_URL}/health")
        assert r.status_code == 200

    def test_live(self):
        r = requests.get(f"{BASE_URL}/health/live")
        assert r.status_code == 200
        assert r.json()["status"] == "alive"

    def test_ready(self):
        r = requests.get(f"{BASE_URL}/health/ready")
        assert r.status_code == 200


class TestPrediction:
    def test_single(self, sample_transaction):
        r = requests.post(f"{BASE_URL}/predict", json=sample_transaction)
        assert r.status_code == 200
        d = r.json()
        assert "is_fraud" in d
        assert 0 <= d["fraud_probability"] <= 1
        assert d["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    def test_missing_field(self):
        r = requests.post(f"{BASE_URL}/predict", json={"step": 1})
        assert r.status_code == 422

    def test_invalid_type(self, sample_transaction):
        tx = sample_transaction.copy()
        tx["type"] = "INVALID"
        r = requests.post(f"{BASE_URL}/predict", json=tx)
        assert r.status_code in [400, 422]


class TestModelInfo:
    def test_info(self):
        r = requests.get(f"{BASE_URL}/model/info")
        assert r.status_code == 200
        assert "model_name" in r.json()

    def test_performance(self):
        assert requests.get(f"{BASE_URL}/model/performance").status_code == 200

    def test_threshold(self):
        assert requests.get(f"{BASE_URL}/model/threshold").status_code == 200


class TestMonitoring:
    def test_metrics(self):
        r = requests.get(f"{BASE_URL}/monitoring/metrics")
        assert r.status_code == 200
        assert "total_predictions" in r.json()

    def test_status(self):
        assert requests.get(f"{BASE_URL}/monitoring/status").status_code == 200

    def test_config(self):
        assert requests.get(f"{BASE_URL}/monitoring/config").status_code == 200


class TestDocs:
    def test_swagger(self):
        assert requests.get(f"{BASE_URL}/docs").status_code == 200

    def test_redoc(self):
        assert requests.get(f"{BASE_URL}/redoc").status_code == 200

    def test_openapi(self):
        r = requests.get(f"{BASE_URL}/openapi.json")
        assert r.status_code == 200
        assert "paths" in r.json()
