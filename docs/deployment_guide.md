# 🚀 Deployment Guide

## Overview

This guide explains how to deploy the **Financial Fraud Detection & Risk Monitoring System** in different environments, including local development, cloud infrastructure, and Kubernetes production deployments.

---

# 📦 Deployment Options

## 1️⃣ Local Deployment (Docker Compose)

The easiest way to run the complete application locally is with Docker Compose.

### Start All Services

```powershell
docker compose up -d
```

### Stop All Services

```powershell
docker compose down
```

### View Running Containers

```powershell
docker ps
```

### View Container Logs

```powershell
docker compose logs -f
```

---

## 2️⃣ AWS Deployment (Terraform)

Deploy the infrastructure to AWS using Terraform.

### Navigate to the Terraform Directory

```powershell
cd infrastructure/terraform
```

### Initialize Terraform

```powershell
terraform init
```

### Preview the Infrastructure

```powershell
terraform plan -var="deployment_mode=aws"
```

### Deploy Infrastructure

```powershell
terraform apply -var="deployment_mode=aws"
```

### Destroy Infrastructure (Optional)

```powershell
terraform destroy
```

---

## 3️⃣ Kubernetes Deployment

Deploy all Kubernetes resources.

### Apply Kubernetes Manifests

```powershell
kubectl apply -f infrastructure/kubernetes/
```

### Verify Running Pods

```powershell
kubectl get pods
```

### View Services

```powershell
kubectl get services
```

### View Deployments

```powershell
kubectl get deployments
```

---

# 📋 Prerequisites

Ensure the following software is installed before deployment.

| Requirement           | Version                      |
| --------------------- | ---------------------------- |
| Docker Desktop        | Latest                       |
| Python                | 3.11.9                       |
| PostgreSQL            | Latest (or Docker container) |
| Git                   | Latest                       |
| Terraform             | Latest                       |
| Kubernetes (Optional) | Latest                       |
| kubectl (Optional)    | Latest                       |

---

# 🤖 Required Machine Learning Artifacts

Before deployment, ensure the following files exist.

```text
models/
├── fraud_detection_model.pkl
├── preprocessor.pkl
├── threshold_config.json
├── model_metadata.json
└── model_performance.json
```

---

# ⚙️ Environment Configuration

Copy the example environment file.

```powershell
Copy-Item .env.example .env
```

Edit the `.env` file and configure your environment-specific values.

Example:

```text
API_KEY=your-api-key
SECRET_KEY=your-secret-key
DATABASE_URL=postgresql://user:password@localhost:5432/fraud_db
REDIS_URL=redis://localhost:6379
ENVIRONMENT=development
```

---

# ❤️ Health Checks

After deployment, verify that each service is running correctly.

| Service              | URL                            |
| -------------------- | ------------------------------ |
| FastAPI Health Check | `http://localhost:8000/health` |
| Streamlit Dashboard  | `http://localhost:8501`        |
| Prometheus           | `http://localhost:9090`        |
| Grafana              | `http://localhost:3000`        |

---

# 🧪 Deployment Verification

Verify the API is responding.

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

# 📊 Production Deployment Checklist

Before deploying to production, complete the following checklist.

| Task                         | Status |
| ---------------------------- | ------ |
| Change `SECRET_KEY`          | ☐      |
| Change `API_KEY`             | ☐      |
| Update Database Password     | ☐      |
| Enable HTTPS                 | ☐      |
| Set `ENVIRONMENT=production` | ☐      |
| Configure Monitoring Alerts  | ☐      |
| Enable Backup Strategy       | ☐      |
| Configure Logging            | ☐      |
| Enable Auto Scaling          | ☐      |
| Verify Health Checks         | ☐      |

---

# 🔒 Production Security Recommendations

- Use strong API keys.
- Rotate secrets regularly.
- Store secrets using a secure secret manager.
- Enable HTTPS using SSL/TLS certificates.
- Restrict database access using firewall rules.
- Enable authentication for Grafana and Prometheus.
- Enable rate limiting on API endpoints.
- Configure role-based access control (RBAC).
- Encrypt sensitive data at rest and in transit.

---

# 📈 Monitoring After Deployment

Ensure the following monitoring tools are active.

| Tool                    | Purpose               |
| ----------------------- | --------------------- |
| Prometheus              | Metrics collection    |
| Grafana                 | Monitoring dashboards |
| Evidently AI            | Data drift detection  |
| MLflow                  | Model tracking        |
| FastAPI Health Endpoint | API health monitoring |

---

# 🔄 Deployment Workflow

```text
Prepare Environment
        │
        ▼
Configure .env
        │
        ▼
Build Docker Images
        │
        ▼
Deploy Services
        │
        ▼
Run Database
        │
        ▼
Start API
        │
        ▼
Launch Dashboard
        │
        ▼
Verify Health Checks
        │
        ▼
Enable Monitoring
        │
        ▼
Production Ready
```

---

# 📌 Deployment Summary

The **Financial Fraud Detection & Risk Monitoring System** supports multiple deployment options for development and production environments.

Supported deployment methods include:

- ✅ Docker Compose for local development
- ✅ AWS deployment using Terraform
- ✅ Kubernetes for scalable production deployments
- ✅ Environment-based configuration
- ✅ Integrated health checks
- ✅ Monitoring with Prometheus and Grafana
- ✅ Production-ready security recommendations
- ✅ Automated infrastructure provisioning
