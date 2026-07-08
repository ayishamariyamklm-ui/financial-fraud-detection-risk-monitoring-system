"""Performance tests for API latency."""

import statistics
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


class TestLatency:
    def _measure(self, method, url, **kwargs):
        start = time.time()
        r = requests.request(method, url, **kwargs)
        assert r.status_code == 200
        return (time.time() - start) * 1000

    def test_health_latency(self):
        latencies = [self._measure("GET", f"{BASE_URL}/health") for _ in range(50)]
        avg = statistics.mean(latencies)
        assert avg < 50, f"Avg {avg:.2f}ms > 50ms"

    def test_prediction_latency(self, sample_transaction):
        latencies = [
            self._measure("POST", f"{BASE_URL}/predict", json=sample_transaction)
            for _ in range(50)
        ]
        p95 = sorted(latencies)[int(len(latencies) * 0.95)]
        print(f"\nPrediction: Avg={statistics.mean(latencies):.2f}ms P95={p95:.2f}ms")
        assert p95 < 400, f"P95 {p95:.2f}ms > 400ms"

    def test_concurrent(self, sample_transaction):
        import concurrent.futures

        def req():
            return requests.post(f"{BASE_URL}/predict", json=sample_transaction)

        start = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            futures = [ex.submit(req) for _ in range(50)]
            responses = [f.result() for f in futures]
        elapsed = time.time() - start
        success = sum(1 for r in responses if r.status_code == 200)
        print(
            f"\nConcurrent: {success}/50 OK in {elapsed:.2f}s ({50/elapsed:.2f} req/s)"
        )
        assert success >= 48
