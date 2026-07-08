# 🎯 Problem Statement

## Challenge

Financial institutions lose **$50B+ annually** to fraud. Current rule-based systems:

- ❌ Miss sophisticated fraud
- ❌ High false positive rate (5-10%)
- ❌ Slow manual review
- ❌ Poor customer experience

## Solution

Build an **ML-powered fraud detection system** that:

- ✅ Detects fraud in real-time (<100ms)
- ✅ Reduces false positives (<0.5%)
- ✅ Provides explainable decisions (SHAP)
- ✅ Monitors model performance continuously

## Success Criteria

| Metric    | Target  |
| --------- | ------- |
| ROC-AUC   | > 0.90  |
| F1 Score  | > 0.80  |
| Precision | > 0.80  |
| Recall    | > 0.75  |
| Latency   | < 100ms |
| Uptime    | > 99%   |

## Dataset

- **Source**: PaySim Synthetic Financial Dataset
- **Size**: 6.3M transactions
- **Fraud Rate**: 0.13%
- **Types**: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER

## Out of Scope

- Real bank integration
- Mobile app
- Cryptocurrency fraud
- Cross-border complexity
