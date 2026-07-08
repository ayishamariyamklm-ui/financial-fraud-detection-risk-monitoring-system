# 🚀 API Documentation

## Overview

The **Financial Fraud Detection & Risk Monitoring System API** provides RESTful endpoints for real-time fraud prediction, batch processing, model information, health monitoring, and system metrics.

---

# 🌐 Base URL

| Environment                       | URL                           |
| --------------------------------- | ----------------------------- |
| Local Development                 | `http://localhost:8000`       |
| Interactive API Docs (Swagger UI) | `http://localhost:8000/docs`  |
| ReDoc Documentation               | `http://localhost:8000/redoc` |

---

# 🔐 Authentication

All protected endpoints require an API key.

### Request Header

```http
X-API-Key: your-api-key
```

Example:

```http
GET /model/info HTTP/1.1
Host: localhost:8000
X-API-Key: your-api-key
```

---

# 📡 API Endpoints

## ❤️ Health Endpoints

Used for application health monitoring.

| Method | Endpoint        | Description                        |
| ------ | --------------- | ---------------------------------- |
| `GET`  | `/health`       | Returns overall application health |
| `GET`  | `/health/live`  | Kubernetes liveness probe          |
| `GET`  | `/health/ready` | Kubernetes readiness probe         |

---

## 🤖 Prediction Endpoints

Endpoints used for fraud prediction.

| Method | Endpoint         | Description                                  |
| ------ | ---------------- | -------------------------------------------- |
| `POST` | `/predict`       | Predict a single transaction                 |
| `POST` | `/predict/batch` | Predict multiple transactions (maximum 1000) |

---

## 📊 Model Endpoints

Retrieve information about the deployed machine learning model.

| Method | Endpoint             | Description                           |
| ------ | -------------------- | ------------------------------------- |
| `GET`  | `/model/info`        | Returns model metadata                |
| `GET`  | `/model/performance` | Returns evaluation metrics            |
| `GET`  | `/model/threshold`   | Returns fraud threshold configuration |

---

## 📈 Monitoring Endpoints

Used for monitoring application performance and infrastructure.

| Method | Endpoint              | Description                      |
| ------ | --------------------- | -------------------------------- |
| `GET`  | `/monitoring/metrics` | Returns API metrics              |
| `GET`  | `/monitoring/status`  | Returns application status       |
| `GET`  | `/monitoring/config`  | Returns monitoring configuration |

---

# 📝 Example Request

### Endpoint

```http
POST /predict
```

### Request Headers

```http
Content-Type: application/json
X-API-Key: your-api-key
```

### Request Body

```json
{
  "step": 1,
  "type": "TRANSFER",
  "amount": 5000,
  "nameOrig": "C1234",
  "oldbalanceOrg": 5000,
  "newbalanceOrig": 0,
  "nameDest": "C5678",
  "oldbalanceDest": 0,
  "newbalanceDest": 5000
}
```

---

# ✅ Example Response

```json
{
  "is_fraud": true,
  "fraud_probability": 0.85,
  "risk_score": 85.0,
  "risk_level": "HIGH",
  "recommendation": "🚨 HOLD"
}
```

---

# 📖 Response Fields

| Field               | Type    | Description                                     |
| ------------------- | ------- | ----------------------------------------------- |
| `is_fraud`          | Boolean | Indicates whether the transaction is fraudulent |
| `fraud_probability` | Float   | Probability that the transaction is fraudulent  |
| `risk_score`        | Float   | Fraud risk score (0–100)                        |
| `risk_level`        | String  | LOW, MEDIUM, HIGH, or CRITICAL                  |
| `recommendation`    | String  | Recommended business action                     |

---

# 🚨 Error Responses

## Bad Request (400)

```json
{
  "detail": "Invalid request payload."
}
```

---

## Unauthorized (401)

```json
{
  "detail": "Invalid API Key."
}
```

---

## Not Found (404)

```json
{
  "detail": "Endpoint not found."
}
```

---

## Internal Server Error (500)

```json
{
  "detail": "Internal server error."
}
```

---

# 📊 HTTP Status Codes

| Status Code                 | Meaning                        |
| --------------------------- | ------------------------------ |
| `200 OK`                    | Request completed successfully |
| `201 Created`               | Resource created successfully  |
| `400 Bad Request`           | Invalid request                |
| `401 Unauthorized`          | Missing or invalid API key     |
| `404 Not Found`             | Resource not found             |
| `422 Unprocessable Entity`  | Validation failed              |
| `500 Internal Server Error` | Unexpected server error        |

---

# 🔒 Security Features

- API Key Authentication
- JWT Token Support (optional)
- HTTPS Encryption (Production)
- Request Validation using Pydantic
- Rate Limiting
- Input Sanitization
- SQL Injection Protection
- Audit Logging

---

# 📈 API Performance

| Metric                 | Target                 |
| ---------------------- | ---------------------- |
| Average Response Time  | <100 ms                |
| Throughput             | >1,000 Requests/Second |
| Availability           | >99.9%                 |
| Batch Prediction Limit | 1,000 Transactions     |

---

# 📚 Interactive API Documentation

FastAPI automatically generates interactive API documentation.

| Documentation | URL                           |
| ------------- | ----------------------------- |
| Swagger UI    | `http://localhost:8000/docs`  |
| ReDoc         | `http://localhost:8000/redoc` |

---

# 📌 Summary

The Financial Fraud Detection API provides secure, scalable, and high-performance REST endpoints for:

- ✅ Real-time fraud prediction
- ✅ Batch fraud detection
- ✅ Model metadata retrieval
- ✅ Performance metrics
- ✅ Health monitoring
- ✅ Production monitoring
- ✅ Secure authentication
- ✅ Interactive API documentation
