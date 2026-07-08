# 🔐 Security & Privacy

## Authentication

- API key (`X-API-Key` header)
- JWT tokens for users
- bcrypt password hashing

## Encryption

- TLS in transit (production)
- AES-256 at rest
- Encrypted backups

## Access Controls

- Role-based access (RBAC)
- Least privilege principle
- Audit logging

## Data Privacy

- GDPR compliant
- No PII stored unnecessarily
- Data anonymization
- Right to delete

## Vulnerability Management

- Dependency scanning (Safety, Bandit)
- Docker image scanning (Trivy)
- Regular updates

## Rate Limiting

- Default: 100 req/min
- Prediction: 60 req/min
- Batch: 10 req/min
