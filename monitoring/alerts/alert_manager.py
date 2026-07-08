"""Alert Manager for fraud detection."""

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "monitoring" / "alerts" / "alert_config.yaml"
LOGS_DIR = PROJECT_ROOT / "monitoring" / "logs"


class AlertManager:
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or CONFIG_PATH
        self.config = self._load_config()
        self._history: Dict[str, datetime] = {}
        self._counts = defaultdict(int)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

    def _load_config(self) -> Dict:
        if not self.config_path.exists():
            return {}
        try:
            with open(self.config_path) as f:
                return yaml.safe_load(f) or {}
        except:
            return {}

    def _in_cooldown(self, key: str, minutes: int) -> bool:
        last = self._history.get(key)
        if last is None:
            return False
        return datetime.utcnow() - last < timedelta(minutes=minutes)

    def send_alert(
        self,
        severity: str,
        message: str,
        subject: str = "Alert",
        alert_key: Optional[str] = None,
        cooldown: int = 5,
    ) -> Dict[str, bool]:
        if not self.config.get("global", {}).get("enabled", True):
            return {}

        key = alert_key or f"{severity}:{subject}"
        if self._in_cooldown(key, cooldown):
            return {}

        levels = self.config.get("severity_levels", {})
        channels = levels.get(severity, {}).get("channels", ["console"])

        results = {}
        for ch in channels:
            if ch == "console":
                icon = levels.get(severity, {}).get("icon", "⚠️")
                print(f"\n{icon} [{severity.upper()}] {message}")
                results["console"] = True
            elif ch == "file":
                try:
                    log_entry = json.dumps(
                        {
                            "timestamp": datetime.utcnow().isoformat(),
                            "severity": severity,
                            "message": message,
                        }
                    )
                    logger.warning(log_entry)
                    results["file"] = True
                except:
                    results["file"] = False

        self._history[key] = datetime.utcnow()
        self._counts[key] += 1
        return results

    def alert_high_fraud(self, tx_id: str, amount: float, prob: float, risk: str):
        self.send_alert(
            "high",
            f"🚨 FRAUD: {tx_id} | ${amount:,.2f} | {prob:.2%} | {risk}",
            f"Fraud: {tx_id}",
            f"fraud:{tx_id}",
        )

    def alert_critical_fraud(self, tx_id: str, amount: float, prob: float):
        self.send_alert(
            "critical",
            f"🛑 CRITICAL: {tx_id} | ${amount:,.2f} | {prob:.2%}",
            f"Critical: {tx_id}",
            f"critical:{tx_id}",
            1,
        )

    def alert_model_degradation(self, metric: str, value: float, threshold: float):
        self.send_alert(
            "warning",
            f"⚠️ {metric}: {value:.4f} (threshold: {threshold:.4f})",
            f"Model: {metric}",
            f"model:{metric}",
            60,
        )

    def alert_data_drift(self, score: float, feature: Optional[str] = None):
        self.send_alert(
            "warning",
            f"⚠️ Drift{f' ({feature})' if feature else ''}: {score:.4f}",
            "Drift",
            f"drift:{feature or 'overall'}",
            240,
        )

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total": sum(self._counts.values()),
            "types": len(self._counts),
            "by_type": dict(self._counts),
        }


_manager: Optional[AlertManager] = None


def get_alert_manager() -> AlertManager:
    global _manager
    if _manager is None:
        _manager = AlertManager()
    return _manager


if __name__ == "__main__":
    print("🧪 Testing Alert Manager\n")

    mgr = get_alert_manager()
    mgr.send_alert("info", "System started", "Test")
    mgr.send_alert("warning", "Test warning", "Test")
    mgr.alert_high_fraud("TX001", 50000, 0.92, "HIGH")
    mgr.alert_critical_fraud("TX002", 250000, 0.98)
    mgr.alert_model_degradation("roc_auc", 0.82, 0.85)
    mgr.alert_data_drift(0.65, "amount")

    print(f"\n📊 Stats: {json.dumps(mgr.get_stats(), indent=2)}")
