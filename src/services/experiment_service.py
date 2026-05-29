from typing import Dict, Any, List
from datetime import datetime, timezone
import structlog

logger = structlog.get_logger()

class ExperimentService:
    def __init__(self):
        self._experiments: Dict[str, Dict] = {}

    def create(self, name: str, config: Dict) -> str:
        import uuid
        exp_id = str(uuid.uuid4())[:8]
        self._experiments[exp_id] = {"id": exp_id, "name": name, "config": config,
                                     "status": "created", "created_at": datetime.now(timezone.utc).isoformat()}
        logger.info("experiment_created", id=exp_id, name=name)
        return exp_id

    def get(self, exp_id: str) -> Dict:
        return self._experiments.get(exp_id, {})

    def list_all(self) -> List[Dict]:
        return list(self._experiments.values())

    def update_status(self, exp_id: str, status: str):
        if exp_id in self._experiments:
            self._experiments[exp_id]["status"] = status

experiment_service = ExperimentService()
