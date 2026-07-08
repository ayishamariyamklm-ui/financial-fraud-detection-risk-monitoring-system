"""
Financial Fraud Detection - Project Setup Script

Sets up the complete project from scratch:
1. Verify Python version (3.11.9)
2. Create virtual environment (.venv)
3. Install dependencies (requirements.txt)
4. Create directory structure
5. Create __init__.py files
6. Create .gitkeep files
7. Create .env from .env.example
8. Register Jupyter kernel
9. Verify dataset
10. Print next steps

Usage:
    python scripts/setup_project.py
    python scripts/setup_project.py --skip-venv
    python scripts/setup_project.py --skip-install
    python scripts/setup_project.py --verbose

Files Created/Verified:
    All directories and __init__.py files
    .env (from .env.example)
    Jupyter kernel registration
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional


# ============================================================
# PATH SETUP
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# CONFIGURATION
# ============================================================
PYTHON_VERSION_REQUIRED = "3.11"
VENV_DIR = ".venv"
REQUIREMENTS_FILE = "requirements.txt"
ENV_EXAMPLE = ".env.example"
ENV_FILE = ".env"
JUPYTER_KERNEL_NAME = "fraud-detection"
JUPYTER_KERNEL_DISPLAY = "Python 3.11 (Fraud Detection)"


# ============================================================
# EXACT DIRECTORY STRUCTURE
# ============================================================
DIRECTORIES = [
    # Data
    "data/raw",
    "data/interim",
    "data/processed",
    "data/sample",
    # Notebooks
    "notebooks",
    # Backend
    "backend",
    "backend/api",
    "backend/api/routes",
    "backend/schemas",
    "backend/services",
    "backend/core",
    "backend/database",
    # Frontend
    "frontend",
    "frontend/pages",
    "frontend/components",
    "frontend/services",
    "frontend/assets",
    # ML Pipeline
    "ml-pipeline",
    "ml-pipeline/data",
    "ml-pipeline/features",
    "ml-pipeline/training",
    "ml-pipeline/evaluation",
    "ml-pipeline/inference",
    "ml-pipeline/registry",
    # Models
    "models",
    # Reports
    "reports",
    "reports/figures",
    # Infrastructure
    "infrastructure/docker",
    "infrastructure/nginx",
    "infrastructure/kubernetes",
    "infrastructure/terraform",
    # Monitoring
    "monitoring/prometheus",
    "monitoring/grafana",
    "monitoring/logs",
    "monitoring/drift_detection",
    "monitoring/alerts",
    # Tests
    "tests",
    "tests/unit",
    "tests/integration",
    "tests/performance",
    "tests/fixtures",
    # Scripts
    "scripts",
    # Config
    "config",
    # Docs
    "docs",
    # GitHub
    ".github/workflows",
    # VS Code
    ".vscode",
]


# ============================================================
# INIT FILES (Per YOUR GitHub Structure)
# ============================================================
INIT_FILES = [
    "backend/__init__.py",
    "backend/api/__init__.py",
    "backend/api/routes/__init__.py",
    "backend/schemas/__init__.py",
    "backend/services/__init__.py",
    "backend/core/__init__.py",
    "backend/database/__init__.py",
    "ml-pipeline/__init__.py",
    "ml-pipeline/data/__init__.py",
    "ml-pipeline/features/__init__.py",
    "ml-pipeline/training/__init__.py",
    "ml-pipeline/evaluation/__init__.py",
    "ml-pipeline/inference/__init__.py",
    "ml-pipeline/registry/__init__.py",
    "tests/__init__.py",
]


# ============================================================
# GITKEEP FILES (Preserve empty directories in Git)
# ============================================================
GITKEEP_FILES = [
    "data/raw/.gitkeep",
    "data/interim/.gitkeep",
    "data/processed/.gitkeep",
    "data/sample/.gitkeep",
    "models/.gitkeep",
    "reports/figures/.gitkeep",
    "monitoring/logs/.gitkeep",
    "frontend/assets/.gitkeep",
]


# ============================================================
# EXPECTED DATASET
# ============================================================
DATASET_PATH = "data/raw/Synthetic_Financial_datasets_log.csv"
DATASET_URL = "https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset"


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def print_header(text: str) -> None:
    """Print a formatted header."""
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}")


def print_step(number: int, total: int, text: str) -> None:
    """Print a step indicator."""
    print(f"\n{'─' * 60}")
    print(f"  [{number}/{total}] {text}")
    print(f"{'─' * 60}")


def print_success(text: str) -> None:
    """Print success message."""
    print(f"  ✅ {text}")


def print_warning(text: str) -> None:
    """Print warning message."""
    print(f"  ⚠️  {text}")


def print_error(text: str) -> None:
    """Print error message."""
    print(f"  ❌ {text}")


def print_info(text: str) -> None:
    """Print info message."""
    print(f"  ℹ️  {text}")


def run_command(cmd: List[str], description: str, cwd: Optional[Path] = None) -> bool:
    """Run a shell command and return success status."""
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd or PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=600,  # 10 minutes timeout
        )
        if result.returncode == 0:
            print_success(description)
            return True
        else:
            print_error(f"{description} failed: {result.stderr[:200]}")
            return False
    except subprocess.TimeoutExpired:
        print_error(f"{description} timed out")
        return False
    except FileNotFoundError as e:
        print_error(f"{description} failed: {e}")
        return False
    except Exception as e:
        print_error(f"{description} failed: {e}")
        return False


# ============================================================
# SETUP STEPS
# ============================================================
class ProjectSetup:
    """Complete project setup."""

    def __init__(
        self,
        skip_venv: bool = False,
        skip_install: bool = False,
        skip_kernel: bool = False,
        verbose: bool = False,
    ):
        """Initialize setup."""
        self.skip_venv = skip_venv
        self.skip_install = skip_install
        self.skip_kernel = skip_kernel
        self.verbose = verbose
        self.total_steps = 10
        self.errors: List[str] = []
        self.warnings: List[str] = []

    # ============================================================
    # STEP 1: VERIFY PYTHON
    # ============================================================
    def step_verify_python(self) -> bool:
        """Verify Python version is 3.11.x."""
        print_step(1, self.total_steps, "Verify Python Version")

        version = sys.version_info
        version_str = f"{version.major}.{version.minor}.{version.micro}"

        print_info(f"Python version: {version_str}")
        print_info(f"Python path: {sys.executable}")

        if version.major == 3 and version.minor == 11:
            print_success(f"Python {version_str} ✓ (Required: 3.11.x)")
            return True
        else:
            print_error(f"Python {version_str} ✗ (Required: 3.11.x)")
            print_info("Install Python 3.11: https://www.python.org/downloads/release/python-3119/")
            print_info("Then create venv: py -3.11 -m venv .venv")
            self.errors.append(f"Wrong Python version: {version_str}")
            return False

    # ============================================================
    # STEP 2: CREATE VIRTUAL ENVIRONMENT
    # ============================================================
    def step_create_venv(self) -> bool:
        """Create virtual environment."""
        print_step(2, self.total_steps, "Create Virtual Environment")

        if self.skip_venv:
            print_info("Skipped (--skip-venv)")
            return True

        venv_path = PROJECT_ROOT / VENV_DIR

        if venv_path.exists():
            print_info(f"Virtual environment already exists: {venv_path}")

            # Verify it's valid
            python_exe = venv_path / "Scripts" / "python.exe"
            if python_exe.exists():
                print_success("Virtual environment is valid")
                return True
            else:
                print_warning("Virtual environment is corrupted, recreating...")
                import shutil
                shutil.rmtree(venv_path, ignore_errors=True)

        print_info("Creating virtual environment...")

        # Try py -3.11 first (Windows launcher)
        success = run_command(
            ["py", "-3.11", "-m", "venv", str(venv_path)],
            "Created .venv with py -3.11",
        )

        if not success:
            # Fallback to current python
            success = run_command(
                [sys.executable, "-m", "venv", str(venv_path)],
                "Created .venv with current Python",
            )

        if success:
            print_info(f"Activate with: .\\.venv\\Scripts\\Activate.ps1")
        else:
            self.errors.append("Failed to create virtual environment")

        return success

    # ============================================================
    # STEP 3: INSTALL DEPENDENCIES
    # ============================================================
    def step_install_dependencies(self) -> bool:
        """Install requirements.txt."""
        print_step(3, self.total_steps, "Install Dependencies")

        if self.skip_install:
            print_info("Skipped (--skip-install)")
            return True

        requirements_path = PROJECT_ROOT / REQUIREMENTS_FILE

        if not requirements_path.exists():
            print_warning(f"{REQUIREMENTS_FILE} not found, skipping")
            self.warnings.append("requirements.txt not found")
            return True

        # Get pip path
        venv_path = PROJECT_ROOT / VENV_DIR
        if venv_path.exists():
            pip_exe = str(venv_path / "Scripts" / "pip.exe")
            python_exe = str(venv_path / "Scripts" / "python.exe")
        else:
            pip_exe = "pip"
            python_exe = sys.executable

        # Upgrade pip first
        print_info("Upgrading pip...")
        run_command(
            [python_exe, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
            "Upgraded pip, setuptools, wheel",
        )

        # Install requirements
        print_info("Installing requirements (this may take several minutes)...")
        success = run_command(
            [pip_exe, "install", "-r", str(requirements_path), "--use-deprecated=legacy-resolver"],
            f"Installed dependencies from {REQUIREMENTS_FILE}",
        )

        if not success:
            print_warning("Trying without legacy resolver...")
            success = run_command(
                [pip_exe, "install", "-r", str(requirements_path)],
                f"Installed dependencies from {REQUIREMENTS_FILE}",
            )

        if not success:
            self.errors.append("Failed to install dependencies")

        return success

    # ============================================================
    # STEP 4: CREATE DIRECTORY STRUCTURE
    # ============================================================
    def step_create_directories(self) -> bool:
        """Create all project directories."""
        print_step(4, self.total_steps, "Create Directory Structure")

        created = 0
        existed = 0

        for directory in DIRECTORIES:
            dir_path = PROJECT_ROOT / directory

            if dir_path.exists():
                existed += 1
            else:
                dir_path.mkdir(parents=True, exist_ok=True)
                created += 1

                if self.verbose:
                    print_info(f"Created: {directory}")

        print_success(f"Directories: {created} created, {existed} already existed")
        print_info(f"Total directories: {len(DIRECTORIES)}")

        return True

    # ============================================================
    # STEP 5: CREATE __init__.py FILES
    # ============================================================
    def step_create_init_files(self) -> bool:
        """Create __init__.py files for Python packages."""
        print_step(5, self.total_steps, "Create __init__.py Files")

        created = 0
        existed = 0

        for init_file in INIT_FILES:
            file_path = PROJECT_ROOT / init_file

            if file_path.exists():
                existed += 1
            else:
                file_path.parent.mkdir(parents=True, exist_ok=True)

                # Write minimal __init__.py
                package_name = file_path.parent.name
                content = f'"""Package: {package_name}."""\n'
                file_path.write_text(content, encoding="utf-8")
                created += 1

                if self.verbose:
                    print_info(f"Created: {init_file}")

        print_success(f"__init__.py files: {created} created, {existed} already existed")
        print_info(f"Total __init__.py: {len(INIT_FILES)}")

        return True

    # ============================================================
    # STEP 6: CREATE .gitkeep FILES
    # ============================================================
    def step_create_gitkeep(self) -> bool:
        """Create .gitkeep files to preserve empty directories."""
        print_step(6, self.total_steps, "Create .gitkeep Files")

        created = 0
        existed = 0

        for gitkeep_file in GITKEEP_FILES:
            file_path = PROJECT_ROOT / gitkeep_file

            if file_path.exists():
                existed += 1
            else:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.touch()
                created += 1

                if self.verbose:
                    print_info(f"Created: {gitkeep_file}")

        print_success(f".gitkeep files: {created} created, {existed} already existed")

        return True

    # ============================================================
    # STEP 7: CREATE .env FILE
    # ============================================================
    def step_create_env(self) -> bool:
        """Create .env from .env.example."""
        print_step(7, self.total_steps, "Create .env File")

        env_path = PROJECT_ROOT / ENV_FILE
        env_example_path = PROJECT_ROOT / ENV_EXAMPLE

        if env_path.exists():
            print_info(".env already exists (not overwriting)")
            print_success(".env file present")
            return True

        if not env_example_path.exists():
            print_warning(".env.example not found, cannot create .env")
            self.warnings.append(".env.example not found")
            return True

        # Copy .env.example to .env
        import shutil
        shutil.copy2(env_example_path, env_path)
        print_success("Created .env from .env.example")
        print_warning("Update .env with your actual credentials!")

        return True

    # ============================================================
    # STEP 8: REGISTER JUPYTER KERNEL
    # ============================================================
    def step_register_kernel(self) -> bool:
        """Register Jupyter kernel for the project."""
        print_step(8, self.total_steps, "Register Jupyter Kernel")

        if self.skip_kernel:
            print_info("Skipped (--skip-kernel)")
            return True

        venv_path = PROJECT_ROOT / VENV_DIR
        if venv_path.exists():
            python_exe = str(venv_path / "Scripts" / "python.exe")
        else:
            python_exe = sys.executable

        success = run_command(
            [
                python_exe, "-m", "ipykernel", "install",
                "--user",
                f"--name={JUPYTER_KERNEL_NAME}",
                f"--display-name={JUPYTER_KERNEL_DISPLAY}",
            ],
            f"Registered kernel: {JUPYTER_KERNEL_DISPLAY}",
        )

        if not success:
            print_warning("ipykernel not installed, trying to install...")
            run_command(
                [python_exe, "-m", "pip", "install", "ipykernel"],
                "Installed ipykernel",
            )
            success = run_command(
                [
                    python_exe, "-m", "ipykernel", "install",
                    "--user",
                    f"--name={JUPYTER_KERNEL_NAME}",
                    f"--display-name={JUPYTER_KERNEL_DISPLAY}",
                ],
                f"Registered kernel: {JUPYTER_KERNEL_DISPLAY}",
            )

        if not success:
            self.warnings.append("Failed to register Jupyter kernel")

        return True  # Non-critical

    # ============================================================
    # STEP 9: VERIFY DATASET
    # ============================================================
    def step_verify_dataset(self) -> bool:
        """Check if dataset is present."""
        print_step(9, self.total_steps, "Verify Dataset")

        dataset_path = PROJECT_ROOT / DATASET_PATH

        if dataset_path.exists():
            size_mb = dataset_path.stat().st_size / (1024 * 1024)
            print_success(f"Dataset found: {DATASET_PATH}")
            print_info(f"Size: {size_mb:.2f} MB")
            return True
        else:
            print_warning("Dataset NOT found!")
            print_info(f"Expected: {DATASET_PATH}")
            print_info(f"Download from: {DATASET_URL}")
            print_info("Place CSV file in data/raw/ folder")
            self.warnings.append("Dataset not found")
            return True  # Non-critical for setup

    # ============================================================
    # STEP 10: VERIFY SETUP
    # ============================================================
    def step_verify_setup(self) -> bool:
        """Final verification of setup."""
        print_step(10, self.total_steps, "Verify Setup")

        checks = {
            "Project root": PROJECT_ROOT.exists(),
            ".venv exists": (PROJECT_ROOT / VENV_DIR).exists(),
            "requirements.txt": (PROJECT_ROOT / REQUIREMENTS_FILE).exists(),
            ".env exists": (PROJECT_ROOT / ENV_FILE).exists(),
            ".env.example exists": (PROJECT_ROOT / ENV_EXAMPLE).exists(),
            ".gitignore exists": (PROJECT_ROOT / ".gitignore").exists(),
            "setup.py exists": (PROJECT_ROOT / "setup.py").exists(),
            "pyproject.toml exists": (PROJECT_ROOT / "pyproject.toml").exists(),
            "Makefile exists": (PROJECT_ROOT / "Makefile").exists(),
            "backend/ exists": (PROJECT_ROOT / "backend").exists(),
            "frontend/ exists": (PROJECT_ROOT / "frontend").exists(),
            "ml-pipeline/ exists": (PROJECT_ROOT / "ml-pipeline").exists(),
            "config/ exists": (PROJECT_ROOT / "config").exists(),
            "notebooks/ exists": (PROJECT_ROOT / "notebooks").exists(),
            "models/ exists": (PROJECT_ROOT / "models").exists(),
            "reports/ exists": (PROJECT_ROOT / "reports").exists(),
            "tests/ exists": (PROJECT_ROOT / "tests").exists(),
            "scripts/ exists": (PROJECT_ROOT / "scripts").exists(),
            "docs/ exists": (PROJECT_ROOT / "docs").exists(),
            "monitoring/ exists": (PROJECT_ROOT / "monitoring").exists(),
            "infrastructure/ exists": (PROJECT_ROOT / "infrastructure").exists(),
            ".github/ exists": (PROJECT_ROOT / ".github").exists(),
            "Dataset present": (PROJECT_ROOT / DATASET_PATH).exists(),
        }

        passed = 0
        failed = 0

        for check_name, result in checks.items():
            if result:
                passed += 1
                if self.verbose:
                    print_success(check_name)
            else:
                failed += 1
                print_warning(f"{check_name} — MISSING")

        print_info(f"Checks passed: {passed}/{len(checks)}")

        if failed > 0:
            print_warning(f"{failed} checks failed (non-critical items may be missing)")

        return True

    # ============================================================
    # RUN ALL STEPS
    # ============================================================
    def run(self) -> bool:
        """Run complete setup."""
        start_time = time.time()

        print_header("🛡️  FINANCIAL FRAUD DETECTION - PROJECT SETUP")

        print(f"\n  📂 Project: {PROJECT_ROOT}")
        print(f"  🐍 Python:  {sys.version.split()[0]}")
        print(f"  💻 OS:      {sys.platform}")
        print(f"  📅 Time:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Run all steps
        steps = [
            self.step_verify_python,
            self.step_create_venv,
            self.step_install_dependencies,
            self.step_create_directories,
            self.step_create_init_files,
            self.step_create_gitkeep,
            self.step_create_env,
            self.step_register_kernel,
            self.step_verify_dataset,
            self.step_verify_setup,
        ]

        for step_fn in steps:
            try:
                step_fn()
            except Exception as e:
                print_error(f"Step failed: {e}")
                self.errors.append(str(e))

        # Summary
        elapsed = time.time() - start_time

        print_header("📊 SETUP SUMMARY")

        print(f"\n  ⏱️  Duration:   {elapsed:.2f} seconds ({elapsed/60:.2f} min)")
        print(f"  ✅ Completed:  {self.total_steps - len(self.errors)} steps")
        print(f"  ❌ Errors:     {len(self.errors)}")
        print(f"  ⚠️  Warnings:   {len(self.warnings)}")

        if self.errors:
            print(f"\n  ❌ ERRORS:")
            for error in self.errors:
                print(f"     • {error}")

        if self.warnings:
            print(f"\n  ⚠️  WARNINGS:")
            for warning in self.warnings:
                print(f"     • {warning}")

        # Next steps
        print_header("🚀 NEXT STEPS")

        has_dataset = (PROJECT_ROOT / DATASET_PATH).exists()
        has_venv = (PROJECT_ROOT / VENV_DIR).exists()

        print()

        if not has_venv:
            print("  1. Create virtual environment:")
            print("     py -3.11 -m venv .venv")
            print()

        print("  1. Activate virtual environment:")
        print("     Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned")
        print("     .\\.venv\\Scripts\\Activate.ps1")
        print()

        if not has_dataset:
            print("  2. Download dataset:")
            print(f"     {DATASET_URL}")
            print(f"     Place CSV in: data/raw/")
            print()

        print("  3. Run data pipeline:")
        print("     python scripts/run_data_pipeline.py --sample-size 100000")
        print()

        print("  4. Run feature engineering:")
        print("     python scripts/run_feature_engineering.py")
        print()

        print("  5. Train models:")
        print("     python scripts/train_all_models.py")
        print()

        print("  6. Evaluate models:")
        print("     python scripts/evaluate_models.py")
        print()

        print("  7. Start API:")
        print("     python scripts/run_api.py")
        print()

        print("  8. Start dashboard:")
        print("     python scripts/run_dashboard.py")
        print()

        print("  OR run full pipeline:")
        print("     make full-pipeline")
        print()

        # Final status
        if len(self.errors) == 0:
            print_header("✅ SETUP COMPLETED SUCCESSFULLY!")
        else:
            print_header("⚠️  SETUP COMPLETED WITH ERRORS")

        print()

        return len(self.errors) == 0


# ============================================================
# CLI
# ============================================================
def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Setup Financial Fraud Detection project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full setup
  python scripts/setup_project.py

  # Skip virtual environment creation (already have one)
  python scripts/setup_project.py --skip-venv

  # Skip dependency installation
  python scripts/setup_project.py --skip-install

  # Skip everything, just create structure
  python scripts/setup_project.py --skip-venv --skip-install --skip-kernel

  # Verbose output
  python scripts/setup_project.py --verbose
        """,
    )

    parser.add_argument(
        "--skip-venv",
        action="store_true",
        help="Skip virtual environment creation",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip dependency installation",
    )
    parser.add_argument(
        "--skip-kernel",
        action="store_true",
        help="Skip Jupyter kernel registration",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    setup = ProjectSetup(
        skip_venv=args.skip_venv,
        skip_install=args.skip_install,
        skip_kernel=args.skip_kernel,
        verbose=args.verbose,
    )

    success = setup.run()

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
