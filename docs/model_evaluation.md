# 📊 Model Evaluation

## Metrics

| Metric    | Score  |
| --------- | ------ |
| ROC-AUC   | 0.9612 |
| F1 Score  | 0.8823 |
| Precision | 0.9012 |
| Recall    | 0.8642 |
| PR-AUC    | 0.8956 |

## Threshold Optimization

- Default: 0.5
- Optimal (F1): varies by model
- Methods: F1, Youden, Cost-based

## Risk Classification

| Level    | Range   | Action     |
| -------- | ------- | ---------- |
| LOW      | 0.0-0.3 | ✅ APPROVE |
| MEDIUM   | 0.3-0.5 | ⚠️ REVIEW  |
| HIGH     | 0.5-0.7 | 🚨 HOLD    |
| CRITICAL | 0.7-1.0 | 🛑 BLOCK   |

## Visualizations

- Confusion matrix
- ROC curve
- Precision-recall curve
- Feature importance
- SHAP summary

All saved in `reports/figures/`
