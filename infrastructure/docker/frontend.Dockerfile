FROM python:3.11.9-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && rm -rf /var/lib/apt/lists/*

WORKDIR /build

RUN pip install --upgrade pip setuptools wheel && \
    pip install --user --no-cache-dir \
    numpy==1.26.4 pandas==2.2.3 streamlit==1.40.1 \
    streamlit-option-menu==0.4.0 streamlit-extras==0.5.0 \
    plotly==5.24.1 matplotlib==3.9.2 seaborn==0.13.2 \
    requests==2.32.3 httpx==0.28.1 python-dotenv==1.0.1 \
    pyyaml==6.0.2 loguru==0.7.2

FROM python:3.11.9-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH=/root/.local/bin:$PATH PYTHONPATH=/app \
    STREAMLIT_SERVER_PORT=8501 STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl && rm -rf /var/lib/apt/lists/*

COPY --from=builder /root/.local /root/.local

WORKDIR /app
COPY frontend/ ./frontend/
COPY config/ ./config/
COPY scripts/run_dashboard.py ./scripts/run_dashboard.py

RUN mkdir -p /app/data/sample /app/data/raw /app/models && \
    useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${STREAMLIT_SERVER_PORT}/_stcore/health || exit 1

EXPOSE 8501
CMD ["streamlit", "run", "frontend/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
