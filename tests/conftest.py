"""Shared pytest fixtures."""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml-pipeline"))

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture
def sample_transaction():
    p = FIXTURES_DIR / "sample_transaction.json"
    if p.exists():
        with open(p) as f: return json.load(f)
    return {"step": 100, "type": "PAYMENT", "amount": 50.50, "nameOrig": "C1000000001",
            "oldbalanceOrg": 5000.00, "newbalanceOrig": 4949.50, "nameDest": "M2000000001",
            "oldbalanceDest": 0.00, "newbalanceDest": 0.00}


@pytest.fixture
def fraud_transaction():
    p = FIXTURES_DIR / "fraud_transaction.json"
    if p.exists():
        with open(p) as f: return json.load(f)
    return {"step": 1, "type": "TRANSFER", "amount": 181.00, "nameOrig": "C1231006815",
            "oldbalanceOrg": 181.00, "newbalanceOrig": 0.00, "nameDest": "C1666544295",
            "oldbalanceDest": 0.00, "newbalanceDest": 0.00}


@pytest.fixture
def test_transactions_df():
    p = FIXTURES_DIR / "test_transactions.csv"
    if p.exists(): return pd.read_csv(p)
    return pd.DataFrame([
        {"step": 1, "type": "PAYMENT", "amount": 100, "nameOrig": "C1", "oldbalanceOrg": 1000,
         "newbalanceOrig": 900, "nameDest": "M1", "oldbalanceDest": 0, "newbalanceDest": 0, "isFraud": 0, "isFlaggedFraud": 0},
    ])


@pytest.fixture
def api_base_url():
    return "http://localhost:8000"


def pytest_configure(config):
    config.addinivalue_line("markers", "unit: unit test")
    config.addinivalue_line("markers", "integration: integration test")
    config.addinivalue_line("markers", "performance: performance test")
    config.addinivalue_line("markers", "slow: slow test")
    config.addinivalue_line("markers", "requires_model: needs trained model")
    config.addinivalue_line("markers", "requires_api: needs running API")
