from typing import Dict, Any
import structlog

logger = structlog.get_logger()

class WandBLogger:
    def __init__(self, project: str = "deepforge", enabled: bool = False):
        self._project = project
        self._enabled = enabled
        self._run = None

    def init(self, config: Dict = None):
        if not self._enabled: return
        try:
            import wandb
            self._run = wandb.init(project=self._project, config=config or {})
            logger.info("wandb_initialized", project=self._project)
        except Exception as e:
            logger.warning("wandb_init_failed", error=str(e))

    def log(self, metrics: Dict[str, Any]):
        if self._run:
            try: self._run.log(metrics)
            except: pass

    def finish(self):
        if self._run: self._run.finish()

wandb_logger = WandBLogger()
