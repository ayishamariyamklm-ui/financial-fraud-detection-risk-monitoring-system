# 🎨 Dashboard Guide

## Overview

The **Financial Fraud Detection & Risk Monitoring Dashboard** provides an interactive web interface for monitoring fraud activity, making real-time predictions, analyzing model performance, and tracking overall system health.

Built with **Streamlit**, the dashboard offers multiple pages designed for business users, analysts, and administrators.

---

# 🌐 Dashboard Access

| Environment     | URL                     |
| --------------- | ----------------------- |
| Local Dashboard | `http://localhost:8501` |

---

# 📄 Dashboard Pages

## 1️⃣ Executive Overview

Provides a high-level summary of fraud detection performance and key business metrics.

### Features

- Overall Key Performance Indicators (KPIs)
- Fraud Detection Rate
- Total Transactions Processed
- Fraud vs Normal Transaction Distribution
- Fraud by Transaction Type
- Interactive Summary Charts
- Business Impact Overview

---

## 2️⃣ Fraud Detection Dashboard

Interactive analytics dashboard for exploring transaction data.

### Features

- Search and filter transactions
- Fraud trend analysis
- Transaction type analysis
- Risk-level distribution
- Interactive charts
- Download filtered results
- Export reports

---

## 3️⃣ Transaction Risk Predictor

Allows users to predict fraud risk for new financial transactions.

### Features

- Single transaction prediction
- Batch prediction using CSV upload
- Sample transaction generator
- Fraud probability score
- Risk classification
- Business recommendation

### Prediction Output

- Fraud Probability
- Risk Score
- Risk Level
- Recommended Action
- Prediction Confidence

---

## 4️⃣ Model Performance

Displays machine learning evaluation results.

### Features

- ROC-AUC Score
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Threshold Optimization
- Model Comparison
- Feature Importance

---

## 5️⃣ Fraud Pattern Analysis

Visualizes fraud behavior and transaction characteristics.

### Features

- Fraud by transaction type
- Transaction amount analysis
- Balance pattern analysis
- Time-based fraud analysis
- Fraud hotspots
- SHAP Feature Importance
- Business insights

---

## 6️⃣ System Monitoring

Monitors application health and infrastructure performance.

### Features

- API Health Status
- Database Status
- Redis Cache Status
- Model Information
- API Response Time
- Request Metrics
- System Resource Usage
- Monitoring Dashboard

---

# 🚀 Starting the Dashboard

## Step 1 — Start the Backend API

Open a terminal and run:

```powershell
python scripts/run_api.py
```

---

## Step 2 — Start the Streamlit Dashboard

Open another terminal and run:

```powershell
python scripts/run_dashboard.py
```

---

# 📋 System Requirements

Before launching the dashboard, ensure the following components are available.

## Backend API

- FastAPI server running on **Port 8000**

---

## Dataset

The dataset should be available in:

```text
data/raw/
```

---

## Trained Machine Learning Model

The trained model should exist at:

```text
models/fraud_detection_model.pkl
```

---

## Preprocessor

The preprocessing pipeline should exist at:

```text
models/preprocessor.pkl
```

---

# 📊 Dashboard Workflow

```text
User Opens Dashboard
          │
          ▼
Executive Overview
          │
          ▼
Fraud Analytics
          │
          ▼
Transaction Prediction
          │
          ▼
Model Performance
          │
          ▼
Fraud Pattern Analysis
          │
          ▼
System Monitoring
```

---

# 🔒 Dashboard Security

The dashboard includes several security measures:

- API Key Authentication
- JWT Token Support
- Secure API Communication
- Input Validation
- HTTPS Support (Production)
- Session Management
- Role-Based Access Control (Optional)

---

# 📈 Dashboard Capabilities

| Feature               | Description                   |
| --------------------- | ----------------------------- |
| Real-Time Predictions | Predict fraud instantly       |
| Interactive Charts    | Dynamic fraud analytics       |
| CSV Upload            | Batch prediction support      |
| Model Metrics         | Performance evaluation        |
| Risk Classification   | LOW, MEDIUM, HIGH, CRITICAL   |
| Export Reports        | Download analysis results     |
| Monitoring            | API and infrastructure health |
| Responsive UI         | Desktop-friendly interface    |

---

# 📌 Dashboard Summary

The **Financial Fraud Detection Dashboard** provides a centralized interface for monitoring fraud activity, evaluating machine learning models, predicting transaction risk, and tracking system health.

Key capabilities include:

- ✅ Executive business insights
- ✅ Interactive fraud analytics
- ✅ Real-time fraud prediction
- ✅ Batch transaction processing
- ✅ Model evaluation dashboards
- ✅ Fraud pattern visualization
- ✅ Infrastructure monitoring
- ✅ Exportable reports
- ✅ Production-ready user interface
