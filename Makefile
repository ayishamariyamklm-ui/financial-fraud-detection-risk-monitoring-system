# ============================================================
# Financial Fraud Detection & Risk Monitoring System
# Makefile - Windows Compatible (PowerShell)
# ============================================================

# ============================================================
# CONFIGURATION
# ============================================================
.PHONY: help install install-dev install-all test lint format clean \
        run-api run-dashboard run-pipeline train evaluate register \
        predict reports docker-build docker-up docker-down docker-logs \
        terraform-init terraform-plan terraform-apply terraform-destroy \
        k8s-deploy k8s-delete k8s-status setup-project setup-venv \
        activate-venv freeze update-deps security-check docs-build docs-serve \
        db-migrate db-backup mlflow-ui full-pipeline dev prod

# Python interpreter (uses venv on Windows)
PYTHON := .venv\Scripts\python.exe
PIP := .venv\Scripts\pip.exe
VENV_ACTIVATE := .venv\Scripts\Activate.ps1

# PowerShell command wrapper
PWSH := powershell -NoProfile -ExecutionPolicy Bypass -Command

# Colors for output (Windows PowerShell)
GREEN := $$'\e[32m'
YELLOW := $$'\e[33m'
RED := $$'\e[31m'
BLUE := $$'\e[34m'
NC := $$'\e[0m'

# Project info
PROJECT_NAME := financial-fraud-detection-risk-monitoring-system
PYTHON_VERSION := 3.11.9

# ============================================================
# DEFAULT (help)
# ============================================================
.DEFAULT_GOAL := help

# ============================================================
# HELP - Show all commands
# ============================================================
help:
	@echo ""
	@echo "============================================================"
	@echo "  Financial Fraud Detection - Makefile Commands"
	@echo "============================================================"
	@echo ""
	@echo "SETUP:"
	@echo "  make setup-venv         Create virtual environment (.venv)"
	@echo "  make install            Install core dependencies"
	@echo "  make install-dev        Install with dev tools"
	@echo "  make install-all        Install ALL dependencies"
	@echo "  make setup-project      Complete project setup"
	@echo ""
	@echo "DEVELOPMENT:"
	@echo "  make format             Format code (Black + isort)"
	@echo "  make lint               Lint code (Flake8 + MyPy)"
	@echo "  make test               Run all tests"
	@echo "  make test-unit          Run unit tests only"
	@echo "  make test-integration   Run integration tests"
	@echo "  make test-coverage      Run tests with coverage report"
	@echo "  make security-check     Run security scan (Bandit)"
	@echo ""
	@echo "DATA PIPELINE:"
	@echo "  make run-pipeline       Run data pipeline"
	@echo "  make features           Run feature engineering"
	@echo "  make train              Train all models"
	@echo "  make evaluate           Evaluate models"
	@echo "  make register           Register best model to MLflow"
	@echo "  make full-pipeline      Run entire ML pipeline"
	@echo ""
	@echo "SERVICES:"
	@echo "  make run-api            Start FastAPI backend"
	@echo "  make run-dashboard      Start Streamlit dashboard"
	@echo "  make mlflow-ui          Start MLflow UI"
	@echo "  make predict            Run batch prediction"
	@echo "  make reports            Generate reports"
	@echo ""
	@echo "DOCKER:"
	@echo "  make docker-build       Build all Docker images"
	@echo "  make docker-up          Start all services"
	@echo "  make docker-down        Stop all services"
	@echo "  make docker-logs        View Docker logs"
	@echo "  make docker-status      Check container status"
	@echo ""
	@echo "KUBERNETES:"
	@echo "  make k8s-deploy         Deploy to Kubernetes"
	@echo "  make k8s-delete         Delete K8s resources"
	@echo "  make k8s-status         Check K8s pods status"
	@echo ""
	@echo "TERRAFORM:"
	@echo "  make terraform-init     Initialize Terraform"
	@echo "  make terraform-plan     Plan infrastructure"
	@echo "  make terraform-apply    Apply infrastructure"
	@echo "  make terraform-destroy  Destroy infrastructure"
	@echo ""
	@echo "DATABASE:"
	@echo "  make db-migrate         Run database migrations"
	@echo "  make db-backup          Backup database"
	@echo ""
	@echo "DOCS:"
	@echo "  make docs-build         Build documentation"
	@echo "  make docs-serve         Serve docs locally"
	@echo ""
	@echo "UTILITIES:"
	@echo "  make clean              Clean cache and build files"
	@echo "  make freeze             Freeze dependencies"
	@echo "  make update-deps        Update all dependencies"
	@echo ""
	@echo "SHORTCUTS:"
	@echo "  make dev                Start dev environment (API + Dashboard)"
	@echo "  make prod               Start production stack (Docker)"
	@echo ""
	@echo "============================================================"


# ============================================================
# SETUP COMMANDS
# ============================================================
setup-venv:
	@echo "Creating virtual environment (Python 3.11)..."
	py -3.11 -m venv .venv
	@echo "Virtual environment created!"
	@echo "Activate with: .\\.venv\\Scripts\\Activate.ps1"

install:
	@echo "Installing core dependencies..."
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PIP) install -r requirements.txt --use-deprecated=legacy-resolver
	@echo "Core dependencies installed!"

install-dev:
	@echo "Installing dev dependencies..."
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PIP) install -e ".[dev]" --use-deprecated=legacy-resolver
	@echo "Dev dependencies installed!"

install-all:
	@echo "Installing ALL dependencies..."
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PIP) install -e ".[all]" --use-deprecated=legacy-resolver
	@echo "All dependencies installed!"

setup-project: setup-venv install
	@echo ""
	@echo "============================================================"
	@echo "Project setup complete!"
	@echo "============================================================"
	@echo "Next steps:"
	@echo "  1. Copy .env.example to .env: copy .env.example .env"
	@echo "  2. Download dataset to data/raw/"
	@echo "  3. Run: make run-pipeline"
	@echo "============================================================"


# ============================================================
# CODE QUALITY
# ============================================================
format:
	@echo "Formatting code with Black and isort..."
	$(PYTHON) -m black backend/ ml-pipeline/ frontend/ scripts/ tests/
	$(PYTHON) -m isort backend/ ml-pipeline/ frontend/ scripts/ tests/
	@echo "Code formatted!"

lint:
	@echo "Linting code..."
	$(PYTHON) -m flake8 backend/ ml-pipeline/ frontend/ scripts/ --max-line-length=88 --extend-ignore=E203,W503,E501
	$(PYTHON) -m mypy backend/ --ignore-missing-imports
	@echo "Linting complete!"

security-check:
	@echo "Running security checks..."
	$(PIP) install bandit safety --quiet
	$(PYTHON) -m bandit -r backend/ ml-pipeline/ -ll --skip B101,B601
	$(PYTHON) -m safety check --short-report
	@echo "Security check complete!"


# ============================================================
# TESTING
# ============================================================
test:
	@echo "Running all tests..."
	$(PYTHON) -m pytest tests/ -v --tb=short
	@echo "Tests complete!"

test-unit:
	@echo "Running unit tests..."
	$(PYTHON) -m pytest tests/unit/ -v --tb=short
	@echo "Unit tests complete!"

test-integration:
	@echo "Running integration tests..."
	$(PYTHON) -m pytest tests/integration/ -v --tb=short
	@echo "Integration tests complete!"

test-performance:
	@echo "Running performance tests..."
	$(PYTHON) -m pytest tests/performance/ -v --tb=short
	@echo "Performance tests complete!"

test-coverage:
	@echo "Running tests with coverage..."
	$(PYTHON) -m pytest tests/ -v --cov=backend --cov=ml-pipeline --cov=frontend --cov-report=html --cov-report=term-missing
	@echo "Coverage report generated in htmlcov/"

test-quick:
	@echo "Running quick tests (no slow)..."
	$(PYTHON) -m pytest tests/ -v -m "not slow" --tb=short


# ============================================================
# DATA PIPELINE
# ============================================================
run-pipeline:
	@echo "Running data pipeline..."
	$(PYTHON) scripts/run_data_pipeline.py --sample-size 100000
	@echo "Data pipeline complete!"

run-pipeline-full:
	@echo "Running FULL data pipeline..."
	$(PYTHON) scripts/run_data_pipeline.py
	@echo "Full data pipeline complete!"

features:
	@echo "Running feature engineering..."
	$(PYTHON) scripts/run_feature_engineering.py
	@echo "Feature engineering complete!"

train:
	@echo "Training all models..."
	$(PYTHON) scripts/train_all_models.py
	@echo "Model training complete!"

evaluate:
	@echo "Evaluating models..."
	$(PYTHON) scripts/evaluate_models.py
	@echo "Evaluation complete!"

register:
	@echo "Registering best model to MLflow..."
	$(PYTHON) scripts/register_best_model.py
	@echo "Model registered!"

register-prod:
	@echo "Registering AND promoting to Production..."
	$(PYTHON) scripts/register_best_model.py --promote-to-production
	@echo "Model promoted to Production!"

full-pipeline: run-pipeline features train evaluate register
	@echo ""
	@echo "============================================================"
	@echo "FULL PIPELINE COMPLETE!"
	@echo "============================================================"


# ============================================================
# SERVICES
# ============================================================
run-api:
	@echo "Starting FastAPI backend..."
	@echo "API will be available at: http://localhost:8000"
	@echo "API docs: http://localhost:8000/docs"
	$(PYTHON) scripts/run_api.py

run-dashboard:
	@echo "Starting Streamlit dashboard..."
	@echo "Dashboard will be available at: http://localhost:8501"
	$(PYTHON) scripts/run_dashboard.py

mlflow-ui:
	@echo "Starting MLflow UI..."
	@echo "MLflow UI: http://localhost:5000"
	$(PYTHON) -m mlflow ui --backend-store-uri file:./mlruns --port 5000

predict:
	@echo "Running batch prediction..."
	$(PYTHON) scripts/batch_predict.py --input data/sample/sample_prediction_input.csv
	@echo "Prediction complete!"

reports:
	@echo "Generating reports..."
	$(PYTHON) scripts/generate_reports.py
	@echo "Reports generated!"


# ============================================================
# DOCKER
# ============================================================
docker-build:
	@echo "Building all Docker images..."
	docker compose build
	@echo "Docker images built!"

docker-build-no-cache:
	@echo "Building all Docker images (no cache)..."
	docker compose build --no-cache
	@echo "Docker images built!"

docker-up:
	@echo "Starting Docker services..."
	docker compose up -d backend frontend postgres redis
	@echo "Docker services started!"
	@echo ""
	@echo "Services available at:"
	@echo "  API:       http://localhost:8000"
	@echo "  Dashboard: http://localhost:8501"

docker-up-all:
	@echo "Starting ALL Docker services..."
	docker compose --profile production --profile mlops --profile tools up -d
	@echo "All services started!"

docker-up-monitoring:
	@echo "Starting monitoring stack..."
	docker compose up -d prometheus grafana node-exporter
	@echo "Monitoring stack started!"
	@echo ""
	@echo "  Prometheus: http://localhost:9090"
	@echo "  Grafana:    http://localhost:3000 (admin/admin)"

docker-down:
	@echo "Stopping Docker services..."
	docker compose down
	@echo "Docker services stopped!"

docker-down-volumes:
	@echo "Stopping Docker services and removing volumes..."
	docker compose down -v
	@echo "Docker services stopped and volumes removed!"

docker-logs:
	@echo "Viewing Docker logs..."
	docker compose logs -f

docker-logs-backend:
	docker compose logs -f backend

docker-logs-frontend:
	docker compose logs -f frontend

docker-status:
	@echo "Docker container status:"
	docker compose ps

docker-clean:
	@echo "Cleaning Docker (removing stopped containers, images, volumes)..."
	docker system prune -f
	@echo "Docker cleaned!"

docker-restart:
	@echo "Restarting Docker services..."
	docker compose restart
	@echo "Services restarted!"


# ============================================================
# KUBERNETES
# ============================================================
k8s-deploy:
	@echo "Deploying to Kubernetes..."
	kubectl apply -f infrastructure/kubernetes/
	@echo "Deployment complete!"

k8s-delete:
	@echo "Deleting Kubernetes resources..."
	kubectl delete -f infrastructure/kubernetes/
	@echo "Resources deleted!"

k8s-status:
	@echo "Kubernetes pods status:"
	kubectl get pods -n fraud-detection

k8s-logs:
	@echo "Viewing pod logs..."
	kubectl logs -n fraud-detection -l app=fraud-backend --tail=100 -f

k8s-restart:
	@echo "Restarting deployments..."
	kubectl rollout restart deployment/fraud-backend -n fraud-detection
	kubectl rollout restart deployment/fraud-frontend -n fraud-detection
	@echo "Deployments restarted!"

k8s-port-forward:
	@echo "Port forwarding services..."
	@echo "  Frontend: http://localhost:8501"
	kubectl port-forward -n fraud-detection service/frontend-service 8501:8501


# ============================================================
# TERRAFORM
# ============================================================
terraform-init:
	@echo "Initializing Terraform..."
	cd infrastructure/terraform && terraform init
	@echo "Terraform initialized!"

terraform-plan:
	@echo "Planning Terraform (local mode)..."
	cd infrastructure/terraform && terraform plan -var="deployment_mode=local"

terraform-plan-aws:
	@echo "Planning Terraform (AWS mode)..."
	cd infrastructure/terraform && terraform plan

terraform-apply:
	@echo "Applying Terraform (local mode)..."
	cd infrastructure/terraform && terraform apply -var="deployment_mode=local" -auto-approve
	@echo "Infrastructure deployed!"

terraform-apply-aws:
	@echo "Applying Terraform (AWS mode)..."
	cd infrastructure/terraform && terraform apply -auto-approve
	@echo "AWS infrastructure deployed!"

terraform-destroy:
	@echo "Destroying Terraform infrastructure..."
	cd infrastructure/terraform && terraform destroy -auto-approve
	@echo "Infrastructure destroyed!"

terraform-output:
	@echo "Terraform outputs:"
	cd infrastructure/terraform && terraform output

terraform-fmt:
	@echo "Formatting Terraform files..."
	cd infrastructure/terraform && terraform fmt -recursive
	@echo "Terraform files formatted!"


# ============================================================
# DATABASE
# ============================================================
db-migrate:
	@echo "Running database migrations..."
	$(PYTHON) -m alembic upgrade head
	@echo "Migrations complete!"

db-migration-create:
	@echo "Creating new migration..."
	$(PYTHON) -m alembic revision --autogenerate -m "$(MESSAGE)"

db-backup:
	@echo "Backing up database..."
	@$(PWSH) "$$date = Get-Date -Format 'yyyyMMdd_HHmmss'; docker exec fraud-postgres pg_dump -U postgres fraud_detection_db > backups/backup_$$date.sql"
	@echo "Database backed up!"

db-shell:
	@echo "Opening PostgreSQL shell..."
	docker exec -it fraud-postgres psql -U postgres -d fraud_detection_db


# ============================================================
# DOCUMENTATION
# ============================================================
docs-build:
	@echo "Building documentation..."
	$(PYTHON) -m mkdocs build
	@echo "Documentation built in site/"

docs-serve:
	@echo "Serving documentation..."
	@echo "Docs available at: http://localhost:8080"
	$(PYTHON) -m mkdocs serve -a 0.0.0.0:8080

docs-deploy:
	@echo "Deploying docs to GitHub Pages..."
	$(PYTHON) -m mkdocs gh-deploy
	@echo "Docs deployed!"


# ============================================================
# UTILITIES
# ============================================================
clean:
	@echo "Cleaning cache and build files..."
	@$(PWSH) "Get-ChildItem -Path . -Include '__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','htmlcov','build','dist','*.egg-info' -Recurse -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue"
	@$(PWSH) "Get-ChildItem -Path . -Include '*.pyc','*.pyo','.coverage','coverage.xml' -Recurse -Force -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue"
	@echo "Cleaned!"

clean-all: clean
	@echo "Deep clean (including venv, logs)..."
	@$(PWSH) "Remove-Item -Recurse -Force .venv,mlruns,htmlcov,site -ErrorAction SilentlyContinue"
	@echo "Deep clean complete!"

freeze:
	@echo "Freezing dependencies..."
	$(PIP) freeze > requirements-freeze.txt
	@echo "Dependencies frozen in requirements-freeze.txt"

update-deps:
	@echo "Updating dependencies..."
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PIP) install --upgrade -r requirements.txt --use-deprecated=legacy-resolver
	@echo "Dependencies updated!"

check-python:
	@echo "Python version:"
	$(PYTHON) --version
	@echo "Pip version:"
	$(PIP) --version
	@echo "Installed packages count:"
	@$(PIP) list | Measure-Object | Select-Object -ExpandProperty Count


# ============================================================
# SHORTCUTS (Common Workflows)
# ============================================================
dev:
	@echo "Starting development environment..."
	@echo "This will start API and Dashboard in separate windows"
	@$(PWSH) "Start-Process powershell -ArgumentList '-NoExit', '-Command', 'make run-api'"
	@$(PWSH) "Start-Sleep -Seconds 3"
	@$(PWSH) "Start-Process powershell -ArgumentList '-NoExit', '-Command', 'make run-dashboard'"
	@echo "Development environment started in separate windows!"

prod: docker-build docker-up docker-up-monitoring
	@echo ""
	@echo "============================================================"
	@echo "PRODUCTION STACK STARTED!"
	@echo "============================================================"
	@echo "API:       http://localhost:8000"
	@echo "Dashboard: http://localhost:8501"
	@echo "MLflow:    http://localhost:5000"
	@echo "Grafana:   http://localhost:3000"
	@echo "============================================================"

full-check: format lint test-quick security-check
	@echo ""
	@echo "============================================================"
	@echo "FULL CHECK COMPLETE!"
	@echo "============================================================"

quick-start: setup-project
	@echo ""
	@echo "============================================================"
	@echo "QUICK START COMPLETE!"
	@echo "============================================================"
	@echo "Now run:"
	@echo "  make run-pipeline    # Process data"
	@echo "  make train           # Train models"
	@echo "  make dev             # Start API + Dashboard"


# ============================================================
# CI/CD HELPERS
# ============================================================
ci-test:
	@echo "Running CI tests..."
	$(PYTHON) -m pytest tests/ -v --tb=short --cov=backend --cov=ml-pipeline --cov-report=xml --cov-report=term-missing

ci-lint:
	@echo "Running CI linting..."
	$(PYTHON) -m black --check backend/ ml-pipeline/ frontend/ scripts/ tests/
	$(PYTHON) -m isort --check-only backend/ ml-pipeline/ frontend/ scripts/ tests/
	$(PYTHON) -m flake8 backend/ ml-pipeline/ frontend/ scripts/ --max-line-length=88 --extend-ignore=E203,W503,E501

ci-build:
	@echo "Building for CI..."
	$(PYTHON) -m build
	@echo "Build complete!"


# ============================================================
# VERSION & INFO
# ============================================================
version:
	@echo "Project: $(PROJECT_NAME)"
	@echo "Python: $(PYTHON_VERSION)"
	@$(PYTHON) --version

info:
	@echo ""
	@echo "============================================================"
	@echo "  Project Information"
	@echo "============================================================"
	@echo "  Name:      $(PROJECT_NAME)"
	@echo "  Python:    $(PYTHON_VERSION)"
	@echo "  Location:  E:\\VS CODE\\..."
	@echo "  Venv:      $(VENV_ACTIVATE)"
	@echo "============================================================"
