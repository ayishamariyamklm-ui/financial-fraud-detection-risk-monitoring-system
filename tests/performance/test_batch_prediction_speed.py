"""Performance tests for batch prediction."""

import time
import pytest
import requests

BASE_URL = "http://localhost:8000"


def is_api_running():
    try:
        return requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200
    except:
        return False


pytestmark = pytest.mark.skipif(not is_api_running(), reason="API not running")


class TestBatchSpeed:
    def test_batch_10(self, sample_transaction):
        payload = {"transactions": [sample_transaction] * 10}
        start = time.time()
        r = requests.post(f"{BASE_URL}/predict/batch", json=payload)
        ms = (time.time() - start) * 1000
        assert r.status_code == 200
        print(f"\nBatch 10: {ms:.2f}ms ({ms/10:.2f}ms/tx)")
        assert ms < 1000

    def test_batch_100(self, sample_transaction):
        payload = {"transactions": [sample_transaction] * 100}
        start = time.time()
        r = requests.post(f"{BASE_URL}/predict/batch", json=payload)
        ms = (time.time() - start) * 1000
        assert r.status_code == 200
        throughput = 100 / (ms / 1000)
        print(f"\nBatch 100: {ms:.2f}ms ({throughput:.2f} tx/s)")
        assert throughput > 50

    def test_batch_1000(self, sample_transaction):
        payload = {"transactions": [sample_transaction] * 1000}
        start = time.time()
        r = requests.post(f"{BASE_URL}/predict/batch", json=payload)
        ms = (time.time() - start) * 1000
        assert r.status_code == 200
        print(f"\nBatch 1000: {ms:.2f}ms")
        assert ms < 30000
