from typing import Dict, Any, List
from collections import defaultdict
import structlog

logger = structlog.get_logger()

class TrainingMetrics:
    def __init__(self):
        self._history: Dict[str, List[float]] = defaultdict(list)

    def record(self, name: str, value: float):
        self._history[name].append(value)

    def get_history(self, name: str) -> List[float]:
        return self._history.get(name, [])

    def get_latest(self, name: str) -> float:
        h = self._history.get(name, [])
        return h[-1] if h else 0.0

    def get_summary(self) -> Dict[str, Any]:
        return {name: {"count": len(vals), "latest": round(vals[-1], 4) if vals else 0,
                        "min": round(min(vals), 4) if vals else 0, "max": round(max(vals), 4) if vals else 0}
                for name, vals in self._history.items()}

training_metrics = TrainingMetrics()
