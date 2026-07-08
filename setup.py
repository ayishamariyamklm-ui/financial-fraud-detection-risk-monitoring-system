"""
Financial Fraud Detection & Risk Monitoring System
Setup configuration for package installation and distribution.

Author: Ayisha Mariyam
License: MIT
Python: 3.11.9
"""

from pathlib import Path
from setuptools import setup, find_packages


# ============================================================
# PROJECT METADATA
# ============================================================
PROJECT_NAME = "financial-fraud-detection-risk-monitoring-system"
VERSION = "1.0.0"
AUTHOR = "Ayisha Mariyam"
AUTHOR_EMAIL = "ayishamariyamklm@gmail.com"
DESCRIPTION = (
    "End-to-end Financial Fraud Detection and Risk Monitoring System "
    "using Machine Learning, FastAPI, Streamlit, and MLOps best practices."
)
URL = "https://github.com/ayishamariyamklm-ui/financial-fraud-detection-risk-monitoring-system"
LICENSE = "MIT"
PYTHON_REQUIRES = ">=3.11,<3.12"


# ============================================================
# PATHS
# ============================================================
HERE = Path(__file__).parent.resolve()


# ============================================================
# LONG DESCRIPTION (from README.md)
# ============================================================
def read_long_description() -> str:
    """Read the README.md file for long description."""
    readme_path = HERE / "README.md"
    if readme_path.exists():
        return readme_path.read_text(encoding="utf-8")
    return DESCRIPTION


# ============================================================
# REQUIREMENTS PARSER
# ============================================================
def read_requirements(filename: str = "requirements.txt") -> list:
    """Parse requirements.txt and return list of dependencies."""
    requirements_path = HERE / filename
    if not requirements_path.exists():
        return []

    requirements = []
    with open(requirements_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Skip empty lines, comments, and -r references
            if not line or line.startswith("#") or line.startswith("-r"):
                continue
            # Remove inline comments
            if "#" in line:
                line = line.split("#")[0].strip()
            if line:
                requirements.append(line)
    return requirements


# ============================================================
# CORE DEPENDENCIES (Minimal for production)
# ============================================================
INSTALL_REQUIRES = [
    # Core Data Science
    "numpy==1.26.4",
    "pandas==2.1.4",
    "scipy==1.13.1",
    "scikit-learn==1.5.2",
    "joblib==1.4.2",
    # ML Models
    "xgboost==2.1.3",
    "lightgbm==4.5.0",
    "imbalanced-learn==0.12.4",
    # Model Explainability
    "shap==0.46.0",
    # Backend API
    "fastapi==0.115.5",
    "uvicorn[standard]==0.32.1",
    "pydantic==2.9.2",
    "pydantic-settings==2.6.1",
    "python-multipart==0.0.17",
    "python-dotenv==1.0.1",
    # Database
    "sqlalchemy==2.0.36",
    "psycopg2-binary==2.9.10",
    "alembic==1.14.0",
    # Cache
    "redis==5.2.0",
    # Frontend
    "streamlit==1.40.1",
    "plotly==5.24.1",
    # Visualization
    "matplotlib==3.9.2",
    "seaborn==0.13.2",
    # HTTP
    "requests==2.32.3",
    "httpx==0.27.2",
    # Monitoring & Logging
    "loguru==0.7.2",
    "prometheus-client==0.21.0",
    # Utilities
    "tqdm==4.67.1",
    "pyyaml==6.0.2",
    "click==8.1.7",
    "rich==13.9.4",
]


# ============================================================
# OPTIONAL DEPENDENCIES (Extras)
# ============================================================
EXTRAS_REQUIRE = {
    # Development tools
    "dev": [
        "black==24.10.0",
        "isort==5.13.2",
        "flake8==7.1.1",
        "mypy==1.13.0",
        "pylint==3.3.1",
        "pre-commit==4.0.1",
    ],
    # Testing framework
    "test": [
        "pytest==8.3.3",
        "pytest-cov==6.0.0",
        "pytest-asyncio==0.24.0",
        "pytest-mock==3.14.0",
        "pytest-xdist==3.6.1",
        "faker==33.0.0",
    ],
    # MLOps
    "mlops": [
        "mlflow==2.17.2",
        "optuna==4.0.0",
        "evidently==0.4.40",
    ],
    # Data Validation
    "validation": [
        "great-expectations==1.2.4",
        "pandera==0.20.4",
    ],
    # Advanced Features
    "advanced": [
        "catboost==1.2.7",
        "pyod==2.0.2",
        "lime==0.2.0.1",
        "feature-engine==1.7.0",
        "category-encoders==2.6.4",
        "alibi-detect==0.12.0",
    ],
    # Background Tasks
    "tasks": [
        "celery==5.4.0",
        "flower==2.0.1",
    ],
    # Documentation
    "docs": [
        "mkdocs==1.6.1",
        "mkdocs-material==9.5.44",
    ],
    # Jupyter Notebooks
    "jupyter": [
        "jupyter==1.1.1",
        "jupyterlab==4.3.1",
        "ipykernel==6.29.5",
        "ipywidgets==8.1.5",
        "notebook==7.3.1",
    ],
    # Security & Authentication
    "security": [
        "python-jose[cryptography]==3.3.0",
        "passlib[bcrypt]==1.7.4",
        "bcrypt==4.2.0",
    ],
    # Monitoring & Error Tracking
    "monitoring": [
        "sentry-sdk[fastapi]==2.18.0",
        "prometheus-fastapi-instrumentator==7.0.0",
    ],
    # Load Testing
    "load-testing": [
        "locust==2.32.4",
    ],
}

# Combine all extras into "all" group
EXTRAS_REQUIRE["all"] = list(
    {pkg for group in EXTRAS_REQUIRE.values() for pkg in group}
)

# Development environment: dev + test + jupyter + mlops
EXTRAS_REQUIRE["dev-full"] = (
    EXTRAS_REQUIRE["dev"]
    + EXTRAS_REQUIRE["test"]
    + EXTRAS_REQUIRE["jupyter"]
    + EXTRAS_REQUIRE["mlops"]
)


# ============================================================
# ENTRY POINTS (Command-line scripts)
# ============================================================
ENTRY_POINTS = {
    "console_scripts": [
        # Data Pipeline
        "fraud-run-pipeline=scripts.run_data_pipeline:main",
        "fraud-feature-engineering=scripts.run_feature_engineering:main",
        # Training
        "fraud-train-all=scripts.train_all_models:main",
        "fraud-evaluate=scripts.evaluate_models:main",
        "fraud-register-model=scripts.register_best_model:main",
        # Serving
        "fraud-api=scripts.run_api:main",
        "fraud-dashboard=scripts.run_dashboard:main",
        # Inference
        "fraud-predict=scripts.batch_predict:main",
        # Reports
        "fraud-reports=scripts.generate_reports:main",
        # Setup
        "fraud-setup=scripts.setup_project:main",
    ],
}


# ============================================================
# CLASSIFIERS (PyPI metadata)
# ============================================================
CLASSIFIERS = [
    # Development Status
    "Development Status :: 4 - Beta",
    # Intended Audience
    "Intended Audience :: Developers",
    "Intended Audience :: Financial and Insurance Industry",
    "Intended Audience :: Science/Research",
    # Topic
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Scientific/Engineering :: Information Analysis",
    "Topic :: Office/Business :: Financial",
    "Topic :: Security",
    "Topic :: Software Development :: Libraries :: Python Modules",
    # License
    "License :: OSI Approved :: MIT License",
    # Operating System
    "Operating System :: OS Independent",
    "Operating System :: Microsoft :: Windows",
    "Operating System :: POSIX :: Linux",
    "Operating System :: MacOS",
    # Programming Language
    "Programming Language :: Python",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: Implementation :: CPython",
    # Framework
    "Framework :: FastAPI",
    "Framework :: Pytest",
    # Environment
    "Environment :: Web Environment",
    "Environment :: Console",
    # Natural Language
    "Natural Language :: English",
    # Typing
    "Typing :: Typed",
]


# ============================================================
# KEYWORDS (for search)
# ============================================================
KEYWORDS = [
    "fraud-detection",
    "financial-fraud",
    "machine-learning",
    "xgboost",
    "lightgbm",
    "anomaly-detection",
    "risk-monitoring",
    "fastapi",
    "streamlit",
    "mlops",
    "mlflow",
    "shap",
    "explainable-ai",
    "real-time-prediction",
    "portfolio-project",
    "data-science",
    "python",
]


# ============================================================
# PROJECT URLS
# ============================================================
PROJECT_URLS = {
    "Homepage": URL,
    "Documentation": f"{URL}/blob/main/docs/README.md",
    "Bug Tracker": f"{URL}/issues",
    "Source Code": URL,
    "Changelog": f"{URL}/blob/main/CHANGELOG.md",
    "CI/CD": f"{URL}/actions",
}


# ============================================================
# PACKAGE DATA (Non-Python files to include)
# ============================================================
PACKAGE_DATA = {
    "": [
        "*.yaml",
        "*.yml",
        "*.json",
        "*.txt",
        "*.md",
        "*.cfg",
        "*.ini",
    ],
    "config": ["*.yaml", "*.yml"],
    "models": ["*.pkl", "*.json"],
}


# ============================================================
# SETUP CONFIGURATION
# ============================================================
setup(
    # Basic Info
    name=PROJECT_NAME,
    version=VERSION,
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    description=DESCRIPTION,
    long_description=read_long_description(),
    long_description_content_type="text/markdown",
    url=URL,
    license=LICENSE,
    # Python & Dependencies
    python_requires=PYTHON_REQUIRES,
    install_requires=INSTALL_REQUIRES,
    extras_require=EXTRAS_REQUIRE,
    # Package Discovery
    packages=find_packages(
        exclude=[
            "tests",
            "tests.*",
            "notebooks",
            "notebooks.*",
            "docs",
            "docs.*",
            "scripts.*",
            "data",
            "data.*",
            "reports",
            "reports.*",
            "monitoring",
            "monitoring.*",
            "infrastructure",
            "infrastructure.*",
        ]
    ),
    include_package_data=True,
    package_data=PACKAGE_DATA,
    # Entry Points
    entry_points=ENTRY_POINTS,
    # PyPI Metadata
    classifiers=CLASSIFIERS,
    keywords=KEYWORDS,
    project_urls=PROJECT_URLS,
    # Behavior
    zip_safe=False,
    platforms=["any"],
)
