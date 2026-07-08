FROM python:3.11.9-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc g++ libpq-dev && rm -rf /var/lib/apt/lists/*

WORKDIR /build

RUN pip install --upgrade pip setuptools wheel && \
    pip install --user --no-cache-dir \
    numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 xgboost==2.1.3 \
    lightgbm==4.5.0 shap==0.46.0 joblib==1.4.2 \
    fastapi==0.115.5 "uvicorn[standard]==0.32.1" pydantic==2.9.2 \
    pydantic-settings==2.6.1 python-multipart==0.0.17 python-dotenv==1.0.1 \
    sqlalchemy==2.0.36 psycopg2-binary==2.9.10 alembic==1.14.0 \
    redis==5.2.0 "python-jose[cryptography]==3.3.0" "passlib[bcrypt]==1.7.4" \
    loguru==0.7.2 prometheus-client==0.21.0 prometheus-fastapi-instrumentator==7.0.0 \
    httpx==0.28.1 pyyaml==6.0.2

FROM python:3.11.9-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH=/root/.local/bin:$PATH PYTHONPATH=/app \
    API_HOST=0.0.0.0 API_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 curl && rm -rf /var/lib/apt/lists/*

COPY --from=builder /root/.local /root/.local

WORKDIR /app
COPY backend/ ./backend/
COPY ml-pipeline/inference/ ./ml-pipeline/inference/
COPY ml-pipeline/__init__.py ./ml-pipeline/__init__.py
COPY config/ ./config/
COPY scripts/run_api.py ./scripts/run_api.py
COPY models/ ./models/

RUN mkdir -p /app/monitoring/logs && \
    useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:${API_PORT}/health || exit 1

EXPOSE 8000
CMD ["python", "scripts/run_api.py"]
