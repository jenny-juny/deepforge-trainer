"""
Checkpoint management for saving and resuming training state.

Supports periodic saving, best-model tracking, and distributed checkpoint consolidation.
"""

import os
import json
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

import torch
import torch.nn as nn
from loguru import logger


class CheckpointManager:
    """
    Manages model checkpoints with configurable retention policy.

    Features:
    - Periodic checkpoint saving
    - Best model tracking by metric
    - Automatic cleanup of old checkpoints
    - Distributed checkpoint consolidation
    - Metadata tracking (epoch, step, metrics, config)
    """

    def __init__(
        self,
        checkpoint_dir: str = "./checkpoints",
        keep_last_n: int = 5,
        save_best_only: bool = False,
        metric_name: str = "val_loss",
        higher_is_better: bool = False,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        self.save_best_only = save_best_only
        self.metric_name = metric_name
        self.higher_is_better = higher_is_better

        self._best_metric = float("inf") if not higher_is_better else float("-inf")
        self._checkpoints: List[str] = []

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        global_step: int,
        metrics: Optional[Dict[str, float]] = None,
        scheduler=None,
        scaler=None,
        config: Optional[Dict[str, Any]] = None,
        is_best: bool = False,
    ) -> str:
        """
        Save a checkpoint.

        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            global_step: Current global step
            metrics: Current metrics
            scheduler: Optional LR scheduler state
            scaler: Optional AMP scaler state
            config: Optional training config
            is_best: Whether this is the best checkpoint

        Returns:
            Path to saved checkpoint
        """
        # Build checkpoint state
        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "metrics": metrics or {},
            "timestamp": datetime.utcnow().isoformat(),
        }

        # Handle DDP models
        model_state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        checkpoint["model_state_dict"] = model_state
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            checkpoint["scaler_state_dict"] = scaler.state_dict()
        if config is not None:
            checkpoint["config"] = config

        # Save checkpoint
        filename = f"checkpoint_epoch{epoch}_step{global_step}.pt"
        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)
        self._checkpoints.append(str(filepath))

        # Save metadata
        meta_path = filepath.with_suffix(".json")
        meta = {
            "epoch": epoch,
            "global_step": global_step,
            "metrics": metrics or {},
            "timestamp": checkpoint["timestamp"],
            "filename": filename,
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            shutil.copy2(filepath, best_path)
            logger.info(f"New best model saved: {best_path}")

        logger.info(f"Checkpoint saved: {filepath}")
        self._cleanup_old_checkpoints()

        return str(filepath)

    def load(
        self,
        checkpoint_path: Optional[str] = None,
        model: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler=None,
        scaler=None,
    ) -> Dict[str, Any]:
        """
        Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint. If None, loads the latest.
            model: Model to restore state into
            optimizer: Optimizer to restore state into
            scheduler: Optional scheduler to restore
            scaler: Optional scaler to restore

        Returns:
            Checkpoint metadata dict
        """
        if checkpoint_path is None:
            checkpoint_path = self._find_latest_checkpoint()
            if checkpoint_path is None:
                logger.warning("No checkpoint found, starting from scratch")
                return {}

        logger.info(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if model is not None and "model_state_dict" in checkpoint:
            model_state = checkpoint["model_state_dict"]
            # Handle DDP model loading
            if hasattr(model, "module"):
                model.module.load_state_dict(model_state)
            else:
                model.load_state_dict(model_state)

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if scaler is not None and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        logger.info(
            f"Checkpoint loaded: epoch={checkpoint.get('epoch', 0)}, "
            f"step={checkpoint.get('global_step', 0)}"
        )

        return checkpoint

    def _find_latest_checkpoint(self) -> Optional[str]:
        """Find the most recent checkpoint file."""
        checkpoints = sorted(
            self.checkpoint_dir.glob("checkpoint_*.pt"),
            key=lambda p: os.path.getmtime(p),
        )
        return str(checkpoints[-1]) if checkpoints else None

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints beyond the retention limit."""
        checkpoints = sorted(self._checkpoints)
        while len(checkpoints) > self.keep_last_n:
            old_path = checkpoints.pop(0)
            if os.path.exists(old_path):
                os.remove(old_path)
                # Also remove the metadata file
                meta_path = old_path.replace(".pt", ".json")
                if os.path.exists(meta_path):
                    os.remove(meta_path)
                logger.info(f"Removed old checkpoint: {old_path}")
        self._checkpoints = checkpoints

    def get_checkpoint_info(self) -> List[Dict[str, Any]]:
        """List all available checkpoints with their metadata."""
        info = []
        for meta_file in sorted(self.checkpoint_dir.glob("checkpoint_*.json")):
            with open(meta_file) as f:
                meta = json.load(f)
            info.append(meta)
        return info
