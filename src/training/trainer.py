"""
Core training loop for single-GPU and basic training workflows.
"""

import time
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from loguru import logger


@dataclass
class TrainingState:
    """Mutable state container for training loop."""
    epoch: int = 0
    global_step: int = 0
    best_metric: float = float("inf")
    training_loss: float = 0.0
    validation_loss: float = 0.0
    learning_rate: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)
    is_complete: bool = False


class Trainer:
    """
    Base trainer implementing the core training loop.

    Handles epoch iteration, gradient accumulation, logging hooks,
    and early stopping integration.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        loss_fn: Optional[Callable] = None,
        device: str = "cuda",
        max_grad_norm: float = 1.0,
        gradient_accumulation_steps: int = 1,
        log_every_n_steps: int = 100,
        eval_every_n_steps: int = 1000,
        early_stopping_patience: Optional[int] = None,
        callbacks: Optional[list] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()
        self.device = torch.device(device)
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.log_every_n_steps = log_every_n_steps
        self.eval_every_n_steps = eval_every_n_steps
        self.early_stopping_patience = early_stopping_patience
        self.callbacks = callbacks or []

        self.model.to(self.device)
        self.state = TrainingState()
        self._no_improvement_count = 0

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 10,
        max_steps: Optional[int] = None,
    ) -> TrainingState:
        """
        Main training loop.

        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            num_epochs: Maximum number of epochs
            max_steps: Optional maximum total steps

        Returns:
            Final training state
        """
        logger.info(f"Starting training for {num_epochs} epochs, max_steps={max_steps}")
        start_time = time.time()

        for epoch in range(num_epochs):
            self.state.epoch = epoch
            self._train_epoch(train_loader)

            if val_loader is not None and (epoch + 1) % max(1, num_epochs // 5) == 0:
                val_loss = self._validate(val_loader)
                self.state.validation_loss = val_loss

                if val_loss < self.state.best_metric:
                    self.state.best_metric = val_loss
                    self._no_improvement_count = 0
                    self._on_improvement()
                else:
                    self._no_improvement_count += 1

                if (
                    self.early_stopping_patience is not None
                    and self._no_improvement_count >= self.early_stopping_patience
                ):
                    logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                    break

            if max_steps and self.state.global_step >= max_steps:
                logger.info(f"Reached max steps ({max_steps}), stopping")
                break

            self._on_epoch_end()

        elapsed = time.time() - start_time
        self.state.is_complete = True
        logger.info(f"Training completed in {elapsed:.1f}s. Best metric: {self.state.best_metric:.4f}")
        return self.state

    def _train_epoch(self, loader: DataLoader):
        """Run a single training epoch."""
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(loader):
            batch = self._to_device(batch)
            loss = self._compute_loss(batch)
            loss = loss / self.gradient_accumulation_steps
            loss.backward()

            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                self.optimizer.step()
                if self.scheduler:
                    self.scheduler.step()
                self.optimizer.zero_grad()
                self.state.global_step += 1

                if self.state.global_step % self.log_every_n_steps == 0:
                    self._on_log()

            epoch_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1

        self.state.training_loss = epoch_loss / max(num_batches, 1)

    def _validate(self, loader: DataLoader) -> float:
        """Run validation loop and return average loss."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in loader:
                batch = self._to_device(batch)
                loss = self._compute_loss(batch)
                total_loss += loss.item()
                num_batches += 1

        return total_loss / max(num_batches, 1)

    def _compute_loss(self, batch) -> torch.Tensor:
        """Compute loss from a batch. Override for custom loss computation."""
        if isinstance(batch, (list, tuple)):
            inputs, targets = batch[0], batch[1]
        elif isinstance(batch, dict):
            inputs = batch["input_ids"] if "input_ids" in batch else batch.get("inputs")
            targets = batch["labels"] if "labels" in batch else batch.get("targets")
        else:
            raise ValueError(f"Unsupported batch type: {type(batch)}")

        outputs = self.model(inputs)
        return self.loss_fn(outputs, targets)

    def _to_device(self, data):
        """Move batch data to the target device."""
        if isinstance(data, torch.Tensor):
            return data.to(self.device)
        elif isinstance(data, (list, tuple)):
            return [self._to_device(d) for d in data]
        elif isinstance(data, dict):
            return {k: self._to_device(v) for k, v in data.items()}
        return data

    def _on_log(self):
        """Called at log intervals."""
        lr = self.optimizer.param_groups[0]["lr"]
        self.state.learning_rate = lr
        logger.info(
            f"Step {self.state.global_step} | "
            f"Loss: {self.state.training_loss:.4f} | "
            f"LR: {lr:.2e}"
        )
        for callback in self.callbacks:
            if hasattr(callback, "on_log"):
                callback.on_log(self.state)

    def _on_epoch_end(self):
        """Called at the end of each epoch."""
        for callback in self.callbacks:
            if hasattr(callback, "on_epoch_end"):
                callback.on_epoch_end(self.state)

    def _on_improvement(self):
        """Called when validation metric improves."""
        logger.info(f"New best metric: {self.state.best_metric:.4f}")
        for callback in self.callbacks:
            if hasattr(callback, "on_improvement"):
                callback.on_improvement(self.state)
