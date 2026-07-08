"""
Financial Fraud Detection - FastAPI Backend Runner

"""

import importlib
import importlib.util
import sys
import warnings
from pathlib import Path

import uvicorn

# ────────────────────────────────────────────────────────────
# Setup
# ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Silence Pydantic "model_" protected-namespace warnings (harmless)
warnings.filterwarnings(
    "ignore",
    message=r'Field "model_.*" in Settings has conflict.*',
    category=UserWarning,
)


# ────────────────────────────────────────────────────────────
# Auto-locate & import Settings
# ────────────────────────────────────────────────────────────
def _import_settings():
    """Locate & import a Settings class from any common project layout."""

    # 1️⃣ Try common module import paths
    module_candidates = [
        "backend.core.config",
        "backend.core.settings",
        "backend.config",
        "backend.settings",
        "backend.app.config",
        "backend.app.settings",
        "backend.app.core.config",
        "backend.app.core.settings",
        "core.config",
        "core.settings",
        "app.config",
        "app.settings",
        "config",
        "settings",
    ]

    errors = []
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "Settings"):
                print(f"✅ Loaded Settings from module: {mod_name}")
                return mod.Settings
        except Exception as e:
            errors.append((mod_name, str(e)))

    # 2️⃣ Filesystem search (skip .venv/site-packages)
    print("🔍 Module import failed — searching filesystem...")
    skip_parts = {".venv", "venv", "site-packages", "__pycache__", ".git"}

    for filename in ("config.py", "settings.py"):
        for path in PROJECT_ROOT.rglob(filename):
            if any(part in skip_parts for part in path.parts):
                continue
            try:
                spec = importlib.util.spec_from_file_location(
                    f"_dyn_{path.stem}", path
                )
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "Settings"):
                    print(f"✅ Loaded Settings from file: {path}")
                    return mod.Settings
            except Exception as e:
                errors.append((str(path), str(e)))

    # 3️⃣ Failure — dump diagnostics
    print("\n❌ Could not locate Settings class.")
    print(f"   Project root: {PROJECT_ROOT}")
    print(f"   Python path[0]: {sys.path[0]}")
    print("\n   Attempts:")
    for name, err in errors[:15]:
        print(f"     - {name}: {err}")
    sys.exit(1)


Settings = _import_settings()

try:
    settings = Settings()
except Exception as e:
    print(f"❌ Error initializing Settings: {e}")
    sys.exit(1)


# ────────────────────────────────────────────────────────────
# Safe attribute access (with sensible defaults)
# ────────────────────────────────────────────────────────────
def _get(name: str, default):
    return getattr(settings, name, default)


# ────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────
def main() -> None:
    """Run the FastAPI server."""
    project_name = _get("project_name", "Fraud Detection API")
    environment  = _get("environment", "development")
    api_host     = _get("api_host", "0.0.0.0")
    api_port     = int(_get("api_port", 8000))
    api_reload   = bool(_get("api_reload", True))
    api_workers  = int(_get("api_workers", 1))
    log_level    = str(_get("log_level", "info")).lower()
    app_module   = _get("app_module", "backend.main:app")

    print(f"{'=' * 70}")
    print(f"🚀 Starting {project_name}")
    print(f"{'=' * 70}")
    print(f"🌍 Environment : {environment}")
    print(f"🔗 Host        : {api_host}")
    print(f"🔌 Port        : {api_port}")
    print(f"🔄 Reload      : {api_reload}")
    print(f"👷 Workers     : {1 if api_reload else api_workers}")
    print(f"📖 Docs        : http://localhost:{api_port}/docs")
    print(f"📦 App module  : {app_module}")
    print(f"{'=' * 70}")

    uvicorn.run(
        app_module,
        host=api_host,
        port=api_port,
        reload=api_reload,
        workers=1 if api_reload else api_workers,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
