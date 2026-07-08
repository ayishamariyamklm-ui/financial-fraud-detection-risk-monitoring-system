# 📡 Monitoring Strategy

## Components

| Tool       | Purpose            | Port |
| ---------- | ------------------ | ---- |
| Prometheus | Metrics collection | 9090 |
| Grafana    | Visualization      | 3000 |
| Evidently  | Drift detection    | -    |
| Loguru     | Logging            | -    |

## What We Monitor

### Model Performance

- ROC-AUC over time
- Prediction distribution
- Feature importance shifts

### Data Drift

- KS test, PSI, Chi-square
- Check every 6 hours
- Alert if drift_score > 0.5

### System Health

- API latency (target <100ms)
- Error rate (target <1%)
- CPU/Memory usage
- Database connections

### Business Metrics

- Fraud detection rate
- False positive rate
- Amount saved

## Alerts

| Alert        | Severity | Channels              |
| ------------ | -------- | --------------------- |
| API down     | Critical | Console, Email, Slack |
| High latency | Warning  | Console, File         |
| Model drift  | Warning  | Console, Email        |
| Fraud spike  | High     | Console, Email, Slack |
