"""HTTP client for FastAPI backend."""

import os
from typing import Any, Dict, List, Optional
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "dev-api-key-change-me")


class ApiClient:
    def __init__(self, base_url: str = API_BASE_URL, api_key: str = API_KEY):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Content-Type": "application/json", "X-API-Key": api_key}

    def _get(self, endpoint: str) -> Optional[Dict]:
        try:
            r = requests.get(
                f"{self.base_url}{endpoint}", headers=self.headers, timeout=10
            )
            r.raise_for_status()
            return r.json()
        except:
            return None

    def _post(self, endpoint: str, data: Dict) -> Optional[Dict]:
        try:
            r = requests.post(
                f"{self.base_url}{endpoint}",
                headers=self.headers,
                json=data,
                timeout=30,
            )
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError:
            try:
                return {"error": True, "detail": r.json()}
            except:
                return None
        except:
            return None

    def health(self):
        return self._get("/health")

    def detailed_health(self):
        return self._get("/health/ready")

    def predict(self, tx: Dict, explain: bool = False):
        return self._post(f"/predict?include_explanation={str(explain).lower()}", tx)

    def predict_batch(self, txs: List[Dict], explain: bool = False):
        return self._post(
            "/predict/batch", {"transactions": txs, "include_explanations": explain}
        )

    def get_model_info(self):
        return self._get("/model/info")

    def get_model_performance(self):
        return self._get("/model/performance")

    def get_threshold_config(self):
        return self._get("/model/threshold")

    def get_metrics(self):
        return self._get("/monitoring/metrics")

    def get_system_status(self):
        return self._get("/monitoring/status")

    def get_config(self):
        return self._get("/monitoring/config")


@st.cache_resource
def get_api_client() -> ApiClient:
    return ApiClient()


def is_api_available() -> bool:
    return get_api_client().health() is not None
