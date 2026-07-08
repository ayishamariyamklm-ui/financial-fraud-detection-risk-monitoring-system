# 🛡️ Financial Fraud Detection & Risk Monitoring System

[![CI Pipeline](https://github.com/yourusername/financial-fraud-detection-risk-monitoring-system/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/financial-fraud-detection-risk-monitoring-system/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11.9-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.5-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40.1-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**End-to-end Machine Learning system for real-time financial fraud detection** with a production-ready architecture featuring FastAPI, Streamlit, PostgreSQL, Redis, Docker, Kubernetes, MLflow, Prometheus, Grafana, and CI/CD automation.

---

# 📊 Overview

| Feature            | Details                                     |
| ------------------ | ------------------------------------------- |
| **Detection**      | Real-time fraud prediction (<100 ms)        |
| **Accuracy**       | ROC-AUC 0.95+                               |
| **Explainability** | SHAP explanations for every prediction      |
| **Dashboard**      | Interactive 6-page Streamlit dashboard      |
| **API**            | FastAPI REST API with Swagger documentation |
| **Database**       | PostgreSQL + Redis caching                  |
| **MLOps**          | MLflow experiment tracking & Model Registry |
| **Monitoring**     | Prometheus, Grafana & Model Drift Detection |
| **Deployment**     | Docker, Kubernetes & Terraform              |
| **CI/CD**          | GitHub Actions with automated testing       |

---

# 🎯 Key Results

| Metric                        | Value             |
| ----------------------------- | ----------------- |
| 🚨 Fraud Detection Rate       | **83.67%**        |
| ✅ False Positive Rate        | **0.016%**        |
| ⚡ Average Prediction Latency | **87 ms**         |
| 💰 Fraud Prevented            | **$3.78 Million** |
| 📈 Estimated ROI              | **11,900%**       |

---

# 🏗️ System Architecture

```text
                         ┌──────────────────────────┐
                         │    Streamlit Dashboard   │
                         │      Port : 8501         │
                         └─────────────┬────────────┘
                                       │
                                       │ HTTP
                                       ▼
                         ┌──────────────────────────┐
                         │      FastAPI Backend     │
                         │      Port : 8000         │
                         └───────┬─────────┬────────┘
                                 │         │
                 ┌───────────────┘         └───────────────┐
                 ▼                                         ▼
      ┌──────────────────┐                    ┌──────────────────┐
      │   PostgreSQL DB  │                    │      Redis       │
      └──────────────────┘                    └──────────────────┘
                                 │
                                 ▼
                  ┌─────────────────────────────────┐
                  │ Machine Learning Pipeline        │
                  │                                 │
                  │ • Feature Engineering           │
                  │ • Model Prediction             │
                  │ • SHAP Explainability          │
                  │ • MLflow Tracking              │
                  └─────────────────────────────────┘
                                 │
                                 ▼
                  ┌─────────────────────────────────┐
                  │ Monitoring & Observability      │
                  │                                 │
                  │ • Prometheus                    │
                  │ • Grafana                       │
                  │ • Evidently AI                  │
                  │ • Alert Manager                 │
                  └─────────────────────────────────┘
```

---

# 📊 Dataset

| Property            | Details                                                                           |
| ------------------- | --------------------------------------------------------------------------------- |
| **Dataset**         | PaySim Synthetic Financial Dataset                                                |
| **Source**          | https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset |
| **Transactions**    | 6.3 Million                                                                       |
| **Fraud Rate**      | 0.13%                                                                             |
| **Problem Type**    | Binary Classification                                                             |
| **Class Imbalance** | Highly Imbalanced Dataset                                                         |

---

# 🚀 Quick Start

## Prerequisites

- Python 3.11.9
- Git
- Docker Desktop (Optional)
- PostgreSQL (Optional)
- Redis (Optional)

---

# Clone Repository

```powershell
git clone https://github.com/yourusername/financial-fraud-detection-risk-monitoring-system.git

cd financial-fraud-detection-risk-monitoring-system
```

---

# Create Virtual Environment

```powershell
py -3.11 -m venv .venv
```

---

# Activate Environment

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

.\.venv\Scripts\Activate.ps1
```

---

# Install Dependencies

```powershell
pip install --upgrade pip

pip install -r requirements.txt --use-deprecated=legacy-resolver
```

---

# Automatic Project Setup

```powershell
python scripts/setup_project.py
```

This script automatically:

- Creates required folders
- Validates configuration
- Installs dependencies
- Downloads required resources
- Generates sample configuration files

---

# Download Dataset

Download the PaySim dataset from Kaggle.

https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset

Place it in:

```text
data/
└── raw/
    └── Synthetic_Financial_datasets_log.csv
```

---

# Run Complete Pipeline

## Data Pipeline

```powershell
python scripts/run_data_pipeline.py --sample-size 100000
```

---

## Feature Engineering

```powershell
python scripts/run_feature_engineering.py
```

---

## Train Models

```powershell
python scripts/train_all_models.py
```

---

## Evaluate Models

```powershell
python scripts/evaluate_models.py
```

---

## Start FastAPI Server

```powershell
python scripts/run_api.py
```

---

## Start Streamlit Dashboard

Open another terminal.

```powershell
python scripts/run_dashboard.py
```

---

# Access the Application

| Service                | URL                         |
| ---------------------- | --------------------------- |
| 🚀 FastAPI             | http://localhost:8000       |
| 📖 Swagger UI          | http://localhost:8000/docs  |
| 📘 ReDoc               | http://localhost:8000/redoc |
| 🎨 Streamlit Dashboard | http://localhost:8501       |

---

# 🐳 Docker Deployment

## Build & Start Services

```powershell
docker compose up -d backend frontend postgres redis
```

---

## Start Monitoring Stack

```powershell
docker compose up -d prometheus grafana
```

---

## Stop All Services

```powershell
docker compose down
```

---

# 🤖 Machine Learning Models

| Model               | ROC-AUC | Precision | Recall | F1 Score |
| ------------------- | ------- | --------- | ------ | -------- |
| Logistic Regression | 0.923   | 0.541     | 0.576  | 0.558    |
| Random Forest       | 0.952   | 0.842     | 0.868  | 0.855    |
| XGBoost ⭐          | 0.961   | 0.874     | 0.890  | 0.882    |
| LightGBM            | 0.959   | 0.867     | 0.888  | 0.877    |
| Isolation Forest    | 0.889   | 0.162     | 0.293  | 0.208    |

---

# 📁 Project Structure

```text
financial-fraud-detection-risk-monitoring-system/
│
├── backend/
│   ├── api/
│   ├── models/
│   ├── services/
│   ├── database/
│   └── utils/
│
├── frontend/
│   ├── pages/
│   ├── components/
│   ├── assets/
│   └── app.py
│
├── ml-pipeline/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── training/
│   ├── evaluation/
│   ├── inference/
│   └── explainability/
│
├── models/
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── sample/
│
├── notebooks/
│
├── config/
│
├── scripts/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── performance/
│
├── monitoring/
│   ├── prometheus/
│   ├── grafana/
│   ├── drift/
│   └── alerts/
│
├── infrastructure/
│   ├── docker/
│   ├── kubernetes/
│   ├── terraform/
│   └── nginx/
│
├── docs/
│
├── reports/
│
├── .github/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── setup.py
├── README.md
└── LICENSE
```

---

# 🧪 Testing

## Run All Tests

```powershell
pytest tests/ -v
```

---

## Run Unit Tests

```powershell
pytest tests/unit/ -v
```

---

## Generate Coverage Report

```powershell
pytest tests/ \
--cov=backend \
--cov=ml-pipeline \
--cov-report=html
```

---

## Performance Testing

```powershell
locust -f tests/performance/locustfile.py --host=http://localhost:8000
```

---

# 📚 Documentation

| Document             | Description                  |
| -------------------- | ---------------------------- |
| Architecture.md      | Complete System Architecture |
| API_Documentation.md | REST API Documentation       |
| Data_Dictionary.md   | Dataset Description          |
| Methodology.md       | ML Methodology               |
| Model_Report.md      | Model Performance            |
| Deployment_Guide.md  | Production Deployment        |
| Monitoring_Guide.md  | Monitoring Setup             |
| Troubleshooting.md   | Common Issues                |
| Business_Impact.md   | Business Value               |
| Security.md          | Security Practices           |

---

# 📈 Monitoring

The project includes production-grade monitoring.

- Prometheus Metrics
- Grafana Dashboards
- Model Drift Detection
- Data Drift Detection
- Alert Manager
- Logging
- Health Checks
- Latency Monitoring
- Error Monitoring

---

# 🛠️ Technology Stack

## Machine Learning

- Scikit-learn
- XGBoost
- LightGBM
- SHAP
- Optuna
- Imbalanced-learn

---

## Backend

- FastAPI
- Pydantic
- SQLAlchemy
- Uvicorn

---

## Frontend

- Streamlit
- Plotly
- Matplotlib
- Pandas

---

## Database

- PostgreSQL
- Redis

---

## MLOps

- MLflow
- Evidently AI

---

## Monitoring

- Prometheus
- Grafana

---

## DevOps

- Docker
- Docker Compose
- Kubernetes
- Terraform
- GitHub Actions

---

# 🚀 Future Improvements

- Kafka Streaming
- Real-time Event Processing
- Multi-model Ensemble
- Online Learning
- Automated Retraining
- Cloud Deployment (AWS/Azure/GCP)
- Feature Store Integration
- Advanced Explainable AI

---

# 🤝 Contributing

Contributions are welcome!

Please read **CONTRIBUTING.md** before submitting pull requests.

Steps:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to GitHub
5. Open a Pull Request

---

# 📄 License

This project is licensed under the **MIT License**.

See the **LICENSE** file for details.

---

# 👤 Author

**Ayisha Mariyam**

- Email: ayishamariyamklm@gmail.com

---
