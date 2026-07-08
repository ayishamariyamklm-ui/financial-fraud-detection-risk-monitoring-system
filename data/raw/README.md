# 📊 Raw Data Directory

**Financial Fraud Detection Dataset**

---

## 📁 Contents

| File | Size | Description |
|------|------|-------------|
| `Synthetic_Financial_datasets_log.csv` | ~470 MB | PaySim synthetic fraud dataset |
| `README.md` | ~3 KB | This file |

---

## 📊 Dataset Information

- **Name**: PaySim Synthetic Financial Fraud Dataset
- **Source**: [Kaggle](https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset)
- **License**: CC BY-SA 4.0
- **Records**: ~6.3 million transactions
- **Time Period**: 30 days (744 hours) simulated
- **Fraud Rate**: ~0.13% (highly imbalanced)

---

## 📋 Schema

| # | Column | Type | Description |
|---|--------|------|-------------|
| 1 | `step` | int | Time unit (1 step = 1 hour, max 744) |
| 2 | `type` | string | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER |
| 3 | `amount` | float | Transaction amount |
| 4 | `nameOrig` | string | Sender customer ID |
| 5 | `oldbalanceOrg` | float | Sender balance before |
| 6 | `newbalanceOrig` | float | Sender balance after |
| 7 | `nameDest` | string | Recipient ID |
| 8 | `oldbalanceDest` | float | Recipient balance before |
| 9 | `newbalanceDest` | float | Recipient balance after |
| 10 | `isFraud` | int (0/1) | TARGET: 1 if fraud |
| 11 | `isFlaggedFraud` | int (0/1) | System-flagged as fraud |

---

## 📊 Class Distribution

| Class | Count | Percentage |
|-------|-------|-----------|
| Normal (0) | 6,354,407 | 99.87% |
| Fraud (1) | 8,213 | 0.13% |

---

## 📥 How to Download

### Manual Download
1. Visit [Kaggle Dataset](https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset)
2. Click Download
3. Extract ZIP
4. Place `Synthetic_Financial_datasets_log.csv` in this folder

### Kaggle API
```powershell
pip install kaggle
kaggle datasets download -d sriharshaeedala/financial-fraud-detection-dataset -p data/raw --unzip
