"""
Financial Fraud Detection - Streamlit Dashboard Runner

Starts dashboard at http://localhost:8501
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STREAMLIT_APP = PROJECT_ROOT / "frontend" / "streamlit_app.py"


def main() -> None:
    """Run the Streamlit dashboard."""
    print(f"{'='*70}")
    print("🎨 Starting Fraud Detection Dashboard")
    print(f"{'='*70}")
    print(f"📁 App: {STREAMLIT_APP}")
    print(f"🌐 URL: http://localhost:8501")
    print(f"{'='*70}")

    if not STREAMLIT_APP.exists():
        print(f"❌ Not found: {STREAMLIT_APP}")
        sys.exit(1)

    cmd = [
        sys.executable, "-m", "streamlit", "run", str(STREAMLIT_APP),
        "--server.port=8501",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--theme.base=light",
        "--theme.primaryColor=#1f77b4",
    ]

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped")
    except subprocess.CalledProcessError as e:
        print(f"❌ Streamlit failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
