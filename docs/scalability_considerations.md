# 📈 Scalability

## Current Capacity

- 1,200 req/s (single instance)
- <100ms P95 latency

## Scaling Strategies

### Horizontal

- Kubernetes HPA (2-10 pods)
- Auto-scaling on CPU/memory

### Vertical

- Larger instances
- More Redis memory

### Caching

- Redis prediction cache (TTL: 60s)
- Model loaded once in memory

### Database

- Connection pooling (20 connections)
- Read replicas (future)
- Indexing on transaction_id, created_at

## Bottlenecks

- Model prediction (~50ms)
- Database writes (~10ms)
- SHAP computation (~200ms when enabled)

## Future

- Kafka for streaming
- Microservices split
- CDN for static assets
