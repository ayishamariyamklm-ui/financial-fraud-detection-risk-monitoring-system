# 🐛 Troubleshooting Guide

## Overview

This guide covers the most common issues encountered while developing, deploying, and running the **Financial Fraud Detection & Risk Monitoring System**, along with recommended solutions.

---

# 🚨 Common Issues

## 1️⃣ API Not Starting

### Verify Python Version

Ensure Python **3.11.x** is installed.

```powershell
python --version
```

Expected output:

```text
Python 3.11.x
```

---

### Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

---

### Verify Model Files Exist

```powershell
Test-Path models/fraud_detection_model.pkl
```

If the command returns `False`, train the model before starting the API.

---

# 🤖 Model File Not Found

If the trained model is missing, regenerate it.

```powershell
python scripts/train_all_models.py
```

This will generate:

```text
models/
├── fraud_detection_model.pkl
├── preprocessor.pkl
├── threshold_config.json
├── model_metadata.json
└── model_performance.json
```

---

# 🗄️ Database Connection Failed

Ensure PostgreSQL is running.

### Using Docker

```powershell
docker compose up -d postgres
```

If PostgreSQL is installed locally, verify the connection string inside the `.env` file.

Example:

```text
DATABASE_URL=postgresql://username:password@localhost:5432/fraud_db
```

---

# 📦 Import Errors

If Python cannot locate project modules, set the project root as the Python path.

```powershell
$env:PYTHONPATH="."
python scripts/run_api.py
```

---

# 🔐 PowerShell Execution Policy Error

If PowerShell blocks script execution, temporarily allow local scripts.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Restart the terminal and activate the virtual environment again.

---

# 🚪 Port Already in Use

If port **8000** is occupied, stop the running process.

```powershell
Get-Process -Id (Get-NetTCPConnection -LocalPort 8000).OwningProcess | Stop-Process
```

Alternatively, identify the process manually.

```powershell
Get-NetTCPConnection -LocalPort 8000
```

---

# 🐳 Docker Build Failed

Clean unused Docker resources.

```powershell
docker system prune -a
```

Rebuild the images without cache.

```powershell
docker compose build --no-cache
```

Restart the containers.

```powershell
docker compose up -d
```

---

# ⚡ Slow Predictions

If prediction latency becomes high, consider the following optimizations:

- Ensure Redis is running.
- Reduce batch prediction size.
- Disable SHAP explanations for production inference.
- Verify sufficient CPU and memory resources.
- Use model caching where possible.

---

# 🧪 Tests Failing

Install all development and testing dependencies.

```powershell
pip install -e ".[test]"
```

Run the unit test suite.

```powershell
pytest tests/unit/ -v
```

Run all tests.

```powershell
pytest
```

Generate a coverage report.

```powershell
pytest --cov=.
```

---

# 📂 Missing Dataset

Verify that the dataset exists in the expected location.

```text
data/raw/
```

If missing, download or regenerate the dataset before running the pipeline.

---

# 📊 Monitoring Not Working

Verify that monitoring services are running.

Start Prometheus:

```powershell
docker compose up -d prometheus
```

Start Grafana:

```powershell
docker compose up -d grafana
```

Check monitoring endpoints.

| Service    | URL                     |
| ---------- | ----------------------- |
| Prometheus | `http://localhost:9090` |
| Grafana    | `http://localhost:3000` |

---

# 🔑 Authentication Issues

If API requests return **401 Unauthorized**:

- Verify the API key.
- Ensure the `X-API-Key` header is included.
- Confirm the API key matches the value in `.env`.
- Restart the API after updating environment variables.

---

# ❤️ Health Check Failed

Verify that the API is running.

```powershell
python scripts/run_api.py
```

Test the health endpoint.

```powershell
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "healthy"
}
```

---

# 📋 Quick Diagnostic Checklist

Before reporting an issue, verify the following:

- ✅ Python 3.11.x installed
- ✅ Virtual environment activated
- ✅ Dependencies installed
- ✅ Dataset available
- ✅ Model files generated
- ✅ PostgreSQL running
- ✅ Redis running
- ✅ API started successfully
- ✅ Dashboard running
- ✅ Environment variables configured
- ✅ Docker containers healthy

---

# 🛠️ Useful Commands

## Start API

```powershell
python scripts/run_api.py
```

---

## Start Dashboard

```powershell
python scripts/run_dashboard.py
```

---

## Start Docker Services

```powershell
docker compose up -d
```

---

## View Docker Logs

```powershell
docker compose logs -f
```

---

## Check Running Containers

```powershell
docker ps
```

---

## Run Unit Tests

```powershell
pytest tests/unit/ -v
```

---

## Retrain the Model

```powershell
python scripts/train_all_models.py
```

---

# 📚 Getting Help

If the issue persists, consult the following resources:

| Resource              | Location                     |
| --------------------- | ---------------------------- |
| Project Documentation | `docs/`                      |
| GitHub Issues         | Repository Issues section    |
| Application Logs      | `monitoring/logs/`           |
| API Documentation     | `http://localhost:8000/docs` |
| Monitoring Dashboard  | `http://localhost:3000`      |
| Prometheus Metrics    | `http://localhost:9090`      |

---

# 📌 Troubleshooting Summary

Most issues can be resolved by verifying the following:

- Correct Python version
- Activated virtual environment
- Installed dependencies
- Available trained model files
- Running PostgreSQL and Redis services
- Correct environment variables
- Healthy Docker containers
- Accessible API and dashboard

Following these steps will help ensure the **Financial Fraud Detection & Risk Monitoring System** operates reliably in both development and production environments.
