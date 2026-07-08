"""Integration tests for dashboard connection."""

import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


class TestDashboardConnection:
    def test_api_client_import(self):
        from frontend.services.api_client import ApiClient

        client = ApiClient()
        assert client is not None

    def test_health_check(self):
        from frontend.services.api_client import get_api_client, is_api_available

        if not is_api_available():
            pytest.skip("API not running")
        assert get_api_client().health() is not None

    def test_prediction(self, sample_transaction):
        from frontend.services.api_client import get_api_client, is_api_available

        if not is_api_available():
            pytest.skip("API not running")
        result = get_api_client().predict(sample_transaction)
        assert result is not None
        assert "is_fraud" in result


class TestDataLoader:
    def test_metadata(self):
        from frontend.services.dashboard_data_loader import load_model_metadata

        assert isinstance(load_model_metadata(), dict)

    def test_performance(self):
        from frontend.services.dashboard_data_loader import load_model_performance

        assert isinstance(load_model_performance(), dict)
