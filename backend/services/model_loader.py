"""Model loading service."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from loguru import logger
from backend.core.config import settings
from backend.core.exception_handler import ModelNotLoadedException

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelLoader:
    _instance = None
    _model = None
    _preprocessor = None
    _metadata: Dict = {}
    _threshold_config: Dict = {}
    _performance: Dict = {}
    _feature_names: list = []

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self, force: bool = False) -> None:
        if self._model is not None and not force:
            return

        model_path = PROJECT_ROOT / settings.model_path
        if not model_path.exists():
            raise ModelNotLoadedException(f"Model not found: {model_path}")

        self._model = joblib.load(model_path)
        logger.info(f"✅ Model: {type(self._model).__name__}")

        prep_path = PROJECT_ROOT / settings.preprocessor_path
        if prep_path.exists():
            try:
                self._preprocessor = joblib.load(prep_path)
            except:
                pass

        meta_path = PROJECT_ROOT / settings.model_metadata_path
        if meta_path.exists():
            with open(meta_path, "r") as f:
                self._metadata = json.load(f)
            self._feature_names = self._metadata.get("features", [])

        thresh_path = PROJECT_ROOT / settings.threshold_config_path
        if thresh_path.exists():
            with open(thresh_path, "r") as f:
                self._threshold_config = json.load(f)

        perf_path = PROJECT_ROOT / settings.model_performance_path
        if perf_path.exists():
            with open(perf_path, "r") as f:
                self._performance = json.load(f)

    @property
    def model(self):
        if self._model is None:
            raise ModelNotLoadedException()
        return self._model

    @property
    def preprocessor(self):
        return self._preprocessor

    @property
    def metadata(self):
        return self._metadata

    @property
    def threshold_config(self):
        return self._threshold_config

    @property
    def performance(self):
        return self._performance

    @property
    def feature_names(self):
        return self._feature_names

    @property
    def optimal_threshold(self):
        return self._threshold_config.get(
            "optimal_threshold", settings.default_threshold
        )

    @property
    def model_version(self):
        return self._metadata.get("version", "1.0.0")

    @property
    def model_name(self):
        return self._metadata.get("model_name", "fraud_detection_model")

    @property
    def is_loaded(self):
        return self._model is not None


model_loader = ModelLoader()
