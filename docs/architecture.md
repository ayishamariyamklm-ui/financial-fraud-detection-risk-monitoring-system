# 🏗️ System Architecture

## Overview

The **Financial Fraud Detection & Risk Monitoring System** follows a modular, scalable, and production-ready architecture. It consists of a Streamlit frontend, a FastAPI backend, machine learning services, a PostgreSQL database, Redis cache, monitoring tools, and MLOps components.

```text
                    ┌──────────────────────────────────────────────┐
                    │           Frontend (Streamlit)               │
                    │     6 Interactive Pages + Predictions        │
                    └─────────────────┬────────────────────────────┘
                                      │
                                      │ HTTP/REST
                                      ▼
                    ┌──────────────────────────────────────────────┐
                    │             Backend API (FastAPI)            │
                    │                                              │
                    │  /predict                                    │
                    │  /batch                                      │
                    │  /model                                      │
                    │  /health                                     │
                    └───────────────┬───────────────┬──────────────┘
                                    │               │
                    ┌───────────────▼───────┐   ┌───▼──────────────┐
                    │    PostgreSQL         │   │      Redis       │
                    │ Transaction Storage   │   │ Prediction Cache │
                    └───────────────────────┘   └──────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────────────────────┐
                    │        Prometheus + Grafana                  │
                    │    Monitoring & Performance Dashboards       │
                    └──────────────────────────────────────────────┘
```

---

# 🧩 System Components

| Component   | Technology | Default Port | Purpose                         |
| ----------- | ---------- | -----------: | ------------------------------- |
| Backend API | FastAPI    |         8000 | REST API for fraud prediction   |
| Frontend    | Streamlit  |         8501 | Interactive dashboard           |
| Database    | PostgreSQL |         5432 | Stores transactions and logs    |
| Cache       | Redis      |         6379 | Caches predictions and sessions |
| Monitoring  | Prometheus |         9090 | Collects application metrics    |
| Dashboards  | Grafana    |         3000 | Visualizes system metrics       |
| ML Tracking | MLflow     |         5000 | Tracks experiments and models   |

---

# 💻 Technology Stack

## Machine Learning

- scikit-learn
- XGBoost
- LightGBM
- SHAP

---

## Backend

- FastAPI
- Pydantic
- SQLAlchemy

---

## Frontend

- Streamlit
- Plotly

---

## Database & Caching

- PostgreSQL
- Redis

---

## MLOps

- MLflow
- Optuna
- Evidently AI

---

## DevOps

- Docker
- Kubernetes
- Terraform
- GitHub Actions

---

# 🔄 Data Flow

The complete machine learning workflow is illustrated below:

```text
Raw Transaction Data
          │
          ▼
Data Cleaning & Validation
          │
          ▼
Feature Engineering
          │
          ▼
Model Training
          │
          ▼
Model Evaluation
          │
          ▼
Model Registration (MLflow)
          │
          ▼
FastAPI Deployment
          │
          ▼
Real-Time Fraud Prediction
          │
          ▼
Monitoring & Drift Detection
```

---

# 🔒 Security Features

The system incorporates multiple layers of security to ensure reliable and secure fraud detection.

- ✅ API Key Authentication
- ✅ JWT Token-Based Authorization
- ✅ Role-Based Access Control (RBAC)
- ✅ Request Rate Limiting
- ✅ HTTPS Encryption (Production Environment)
- ✅ Encrypted Data at Rest
- ✅ Secure Environment Variables (`.env`)
- ✅ Input Validation with Pydantic
- ✅ SQL Injection Protection using SQLAlchemy ORM
- ✅ Centralized Logging and Audit Trails

---

# 📊 High-Level Workflow

```text
                User
                  │
                  ▼
         Streamlit Dashboard
                  │
                  ▼
           FastAPI REST API
                  │
      ┌───────────┴───────────┐
      ▼                       ▼
ML Prediction Engine      PostgreSQL
      │                       │
      ▼                       ▼
 Risk Classification      Transaction Logs
      │
      ▼
 Fraud Prediction Result
      │
      ▼
  Monitoring & Metrics
(Prometheus + Grafana)
```

---

# 🎯 Architecture Highlights

- Modular microservice-inspired design
- Real-time fraud prediction (<100 ms)
- RESTful API architecture
- Explainable AI using SHAP
- Scalable cloud deployment
- Containerized using Docker
- Kubernetes-ready deployment
- Continuous monitoring with Prometheus and Grafana
- Experiment tracking using MLflow
- Production-ready security and authentication
- Support for future horizontal scaling
