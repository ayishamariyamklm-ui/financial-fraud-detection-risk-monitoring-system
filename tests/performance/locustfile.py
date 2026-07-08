"""Locust load testing.

Usage:
    locust -f tests/performance/locustfile.py --host=http://localhost:8000
    locust -f tests/performance/locustfile.py --host=http://localhost:8000 --users=10 --spawn-rate=2 --run-time=60s --headless
"""

import random
from locust import HttpUser, between, task  # type: ignore[import]

NORMAL_TXS = [
    {"step": 100, "type": "PAYMENT", "amount": 50.50, "nameOrig": "C1", "oldbalanceOrg": 5000, "newbalanceOrig": 4949.50, "nameDest": "M1", "oldbalanceDest": 0, "newbalanceDest": 0},
    {"step": 200, "type": "CASH_IN", "amount": 1500, "nameOrig": "C2", "oldbalanceOrg": 1000, "newbalanceOrig": 2500, "nameDest": "C3", "oldbalanceDest": 5000, "newbalanceDest": 3500},
]

FRAUD_TXS = [
    {"step": 1, "type": "TRANSFER", "amount": 181, "nameOrig": "C4", "oldbalanceOrg": 181, "newbalanceOrig": 0, "nameDest": "C5", "oldbalanceDest": 0, "newbalanceDest": 0},
    {"step": 250, "type": "CASH_OUT", "amount": 250000, "nameOrig": "C6", "oldbalanceOrg": 250000, "newbalanceOrig": 0, "nameDest": "C7", "oldbalanceDest": 0, "newbalanceDest": 250000},
]


class FraudUser(HttpUser):
    wait_time = between(0.5, 2)

    @task(5)
    def health(self):
        self.client.get("/health")

    @task(30)
    def predict_normal(self):
        self.client.post("/predict", json=random.choice(NORMAL_TXS), name="/predict [normal]")

    @task(5)
    def predict_fraud(self):
        self.client.post("/predict", json=random.choice(FRAUD_TXS), name="/predict [fraud]")

    @task(3)
    def batch(self):
        txs = random.sample(NORMAL_TXS + FRAUD_TXS, min(3, len(NORMAL_TXS + FRAUD_TXS)))
        self.client.post("/predict/batch", json={"transactions": txs}, name="/predict/batch")

    @task(1)
    def metrics(self):
        self.client.get("/monitoring/metrics")

    @task(1)
    def model_info(self):
        self.client.get("/model/info")
