# 🎓 Model Development

## Models Trained

| Model               | ROC-AUC   | F1        | Time |
| ------------------- | --------- | --------- | ---- |
| Logistic Regression | 0.923     | 0.558     | 2s   |
| Random Forest       | 0.952     | 0.855     | 12s  |
| **XGBoost** ⭐      | **0.961** | **0.882** | 9s   |
| LightGBM            | 0.959     | 0.877     | 5s   |
| Isolation Forest    | 0.889     | 0.208     | 6s   |

## Training Pipeline

1. Load engineered features
2. Stratified split (70/15/15)
3. SMOTE (ratio 0.1)
4. Train 5 models
5. Evaluate on validation
6. Select best (ROC-AUC)
7. Save model + metadata

## Hyperparameter Tuning

- Framework: Optuna
- Trials: 50
- Metric: ROC-AUC
- CV: 5-fold stratified

## Best Model: XGBoost

````python
XGBClassifier(
    n_estimators=200, max_depth=8,
    learning_rate=0.1, scale_pos_weight=99,
    eval_metric="auc", tree_method="hist"
)


---
