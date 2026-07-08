# 🤖 Models Directory

**Financial Fraud Detection & Risk Monitoring System**

---

## 📁 Directory Contents

| File                        | Type     | Created By                          | Description                                                              |
| --------------------------- | -------- | ----------------------------------- | ------------------------------------------------------------------------ |
| `README.md`                 | Markdown | Manual                              | This documentation                                                       |
| `fraud_detection_model.pkl` | Pickle   | Notebook 04 / `train_all_models.py` | Trained ML model (best performer)                                        |
| `preprocessor.pkl`          | Pickle   | Notebook 04 / `train_all_models.py` | Data preprocessing pipeline (StandardScaler)                             |
| `threshold_config.json`     | JSON     | Notebook 05 / `evaluate_models.py`  | Classification thresholds & risk bands                                   |
| `model_metadata.json`       | JSON     | Notebook 04 / `train_all_models.py` | Model information, feature list, version details, and framework versions |
| `model_performance.json`    | JSON     | Notebook 04 / `train_all_models.py` | Performance metrics and comparison of all trained models                 |

---

# 🎯 Current Best Model

- **Algorithm:** XGBoost / LightGBM / Random Forest (see `model_metadata.json`)
- **Task:** Binary Classification (Fraud vs Normal Transaction)
- **Training Dataset:** PaySim Synthetic Financial Dataset (~500,000 transactions)
- **Features:** 30+ engineered features
- **Target Variable:** `isFraud`
  - `0` = Normal Transaction
  - `1` = Fraudulent Transaction

---

# 📊 Performance Metrics

| Metric    | Target | Expected |
| --------- | ------ | -------- |
| ROC-AUC   | > 0.90 | 0.95+    |
| F1 Score  | > 0.80 | 0.85+    |
| Precision | > 0.80 | 0.85+    |
| Recall    | > 0.75 | 0.80+    |

> **Note:** Actual values are stored in `model_performance.json`.

---

# 🎯 Risk Classification

| Risk Level   | Fraud Probability | Recommended Action |
| ------------ | ----------------- | ------------------ |
| **LOW**      | 0.00 – 0.30       | ✅ APPROVE         |
| **MEDIUM**   | 0.30 – 0.50       | ⚠️ REVIEW          |
| **HIGH**     | 0.50 – 0.70       | 🚨 HOLD            |
| **CRITICAL** | 0.70 – 1.00       | 🛑 BLOCK           |

> Risk thresholds are configurable in `threshold_config.json`.

---

# 🔧 How to Use

## Load the Model

```python
import joblib

model = joblib.load("models/fraud_detection_model.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")

# Preprocess input
X_processed = preprocessor.transform(X_test)

# Predict labels
predictions = model.predict(X_processed)

# Predict fraud probabilities
probabilities = model.predict_proba(X_processed)[:, 1]
```

---

## Load Model Metadata

```python
import json

with open("models/model_metadata.json", "r") as f:
    metadata = json.load(f)

print(f"Model Name : {metadata['model_name']}")
print(f"Version    : {metadata['version']}")
print(f"Features   : {metadata['features']}")
```

---

## Load Threshold Configuration

```python
import json

with open("models/threshold_config.json", "r") as f:
    config = json.load(f)

threshold = config["optimal_threshold"]
risk_bands = config["risk_bands"]

print("Optimal Threshold:", threshold)
print(risk_bands)
```

---

## Load Performance Metrics

```python
import json

with open("models/model_performance.json", "r") as f:
    performance = json.load(f)

best_model = performance["best_model"]
metrics = performance["best_metrics"]
all_models = performance["all_models"]

print(best_model)
print(metrics)
```

---

# 🔄 Model Lifecycle

## 1. Train Models

Using Jupyter Notebook

```powershell
jupyter notebook notebooks/04_model_training_experiments.ipynb
```

Or using Python script

```powershell
python scripts/train_all_models.py
```

---

## 2. Evaluate Models

```powershell
python scripts/evaluate_models.py
```

---

## 3. Register Best Model to MLflow

```powershell
python scripts/register_best_model.py
```

---

## 4. Deploy the Model API

```powershell
python scripts/run_api.py
```

---

# 📊 Model Features

The trained model uses engineered features generated from:

```
data/processed/fraud_features.csv
```

---

## Raw Features (PaySim Dataset)

- `step` — Time (hours)
- `amount` — Transaction amount
- `oldbalanceOrg` — Sender balance before transaction
- `newbalanceOrig` — Sender balance after transaction
- `oldbalanceDest` — Receiver balance before transaction
- `newbalanceDest` — Receiver balance after transaction
- `type_*` — One-hot encoded transaction type

---

## Engineered Features

- `balance_change_orig`
- `balance_drained_orig`
- `sender_zero_after`
- `amount_to_balance_ratio`
- `log_amount`
- `hour_of_day`
- `is_night`

> The complete feature list is available in:

```
model_metadata.json → features
```

---

# ⚠️ Important Notes

## Git Tracking Policy

| File Type   | Git Status                                    |
| ----------- | --------------------------------------------- |
| `*.pkl`     | Ignored via `.gitignore` (large binary files) |
| `*.json`    | Tracked                                       |
| `README.md` | Tracked                                       |

---

## Regenerating Missing Model Files

If any model artifacts are missing, regenerate them using:

```powershell
python scripts/run_data_pipeline.py --sample-size 500000

python scripts/run_feature_engineering.py

python scripts/train_all_models.py

python scripts/evaluate_models.py
```

---

## Version Compatibility

| Package      | Version |
| ------------ | ------- |
| Python       | 3.11.9  |
| scikit-learn | 1.5.2   |
| XGBoost      | 2.1.3   |
| LightGBM     | 4.5.0   |
| joblib       | 1.4.2   |

The complete dependency versions are stored in:

```
model_metadata.json → framework_versions
```

---

# 📌 Summary

This directory contains all machine learning artifacts required for fraud detection deployment:

- Trained classification model
- Data preprocessing pipeline
- Risk threshold configuration
- Model metadata
- Performance evaluation results
- Documentation for loading, evaluation, deployment, and maintenance

