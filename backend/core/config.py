"""Application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    project_name: str = "Financial Fraud Detection API"
    version: str = "1.0.0"
    environment: str = Field(default="development")
    debug: bool = Field(default=True)
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=1)
    api_reload: bool = Field(default=True)
    cors_origins: List[str] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ]
    )
    secret_key: str = Field(default="change-this-in-production")
    algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=30)
    api_key: str = Field(default="dev-api-key-change-me")
    api_key_header: str = Field(default="X-API-Key")
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/fraud_detection_db"
    )
    database_pool_size: int = Field(default=20)
    database_max_overflow: int = Field(default=10)
    database_echo: bool = Field(default=False)
    redis_host: str = Field(default="localhost")
    redis_port: int = Field(default=6379)
    redis_db: int = Field(default=0)
    redis_password: Optional[str] = Field(default=None)
    model_path: str = Field(default="models/fraud_detection_model.pkl")
    preprocessor_path: str = Field(default="models/preprocessor.pkl")
    threshold_config_path: str = Field(default="models/threshold_config.json")
    model_metadata_path: str = Field(default="models/model_metadata.json")
    model_performance_path: str = Field(default="models/model_performance.json")
    default_threshold: float = Field(default=0.5)
    low_risk_threshold: float = Field(default=0.3)
    medium_risk_threshold: float = Field(default=0.5)
    high_risk_threshold: float = Field(default=0.7)
    critical_risk_threshold: float = Field(default=0.9)
    prometheus_enabled: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
