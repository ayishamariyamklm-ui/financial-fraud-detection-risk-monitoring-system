FROM python:3.11.9-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc g++ libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .

RUN pip install --upgrade pip setuptools wheel && \
    pip install --user --no-cache-dir \
    numpy==1.26.4 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.5.2 \
    joblib==1.4.2 xgboost==2.1.3 lightgbm==4.5.0 catboost==1.2.7 \
    imbalanced-learn==0.12.4 shap==0.46.0 feature-engine==1.7.0 \
    category-encoders==2.6.4 mlflow==2.17.2 optuna==4.0.0 \
    evidently==0.4.33 matplotlib==3.9.2 seaborn==0.13.2 \
    loguru==0.7.2 pyyaml==6.0.2 tqdm==4.67.1 python-dotenv==1.0.1

FROM python:3.11.9-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH=/root/.local/bin:$PATH PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /root/.local /root/.local

WORKDIR /app
COPY ml-pipeline/ ./ml-pipeline/
COPY config/ ./config/
COPY scripts/ ./scripts/

RUN mkdir -p /app/data/raw /app/data/interim /app/data/processed \
    /app/data/sample /app/models /app/reports/figures /app/monitoring/logs && \
    useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

ENTRYPOINT ["python"]
CMD ["scripts/run_data_pipeline.py"]
