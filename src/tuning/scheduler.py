"""
Learning rate scheduler implementations for training optimization.
"""

import math
from typing import Optional, List

from torch.optim.lr_scheduler import (
    LambdaLR,
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    StepLR,
    ExponentialLR,
    OneCycleLR,
    ReduceLROnPlateau,
)
from torch.optim import Optimizer
from loguru import logger


class LearningRateScheduler:
    """
    Unified learning rate scheduler with multiple schedule types.

    Supported schedules:
    - linear_warmup: Linear warmup followed by cosine decay
    - cosine: Cosine annealing
    - cosine_restarts: Cosine annealing with warm restarts
    - onecycle: One cycle policy
    - step: Step decay
    - exponential: Exponential decay
    - reduce_on_plateau: Reduce on metric plateau
    - constant_with_warmup: Constant LR after linear warmup
    - polynomial: Polynomial decay with warmup
    """

    def __init__(
        self,
        optimizer: Optimizer,
        schedule_type: str = "linear_warmup",
        warmup_steps: int = 1000,
        total_steps: int = 100000,
        max_lr: float = 1e-3,
        min_lr: float = 1e-6,
        step_size: int = 10000,
        gamma: float = 0.1,
        T_0: int = 10000,
        T_mult: int = 2,
        patience: int = 10,
        factor: float = 0.5,
        power: float = 1.0,
    ):
        self.optimizer = optimizer
        self.schedule_type = schedule_type
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = min_lr

        self._scheduler = self._build_scheduler(
            schedule_type=schedule_type,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            max_lr=max_lr,
            min_lr=min_lr,
            step_size=step_size,
            gamma=gamma,
            T_0=T_0,
            T_mult=T_mult,
            patience=patience,
            factor=factor,
            power=power,
        )

        logger.info(
            f"LR scheduler initialized: {schedule_type}, "
            f"warmup={warmup_steps}, total={total_steps}"
        )

    def _build_scheduler(self, schedule_type, **kwargs):
        """Build the underlying scheduler."""
        warmup_steps = kwargs["warmup_steps"]
        total_steps = kwargs["total_steps"]
        min_lr = kwargs["min_lr"]

        if schedule_type == "linear_warmup":
            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return max(min_lr / kwargs["max_lr"], 0.5 * (1.0 + math.cos(math.pi * progress)))
            return LambdaLR(self.optimizer, lr_lambda)

        elif schedule_type == "cosine":
            return CosineAnnealingLR(
                self.optimizer, T_max=total_steps - warmup_steps, eta_min=min_lr
            )

        elif schedule_type == "cosine_restarts":
            return CosineAnnealingWarmRestarts(
                self.optimizer, T_0=kwargs["T_0"], T_mult=kwargs["T_mult"], eta_min=min_lr
            )

        elif schedule_type == "onecycle":
            return OneCycleLR(
                self.optimizer,
                max_lr=kwargs["max_lr"],
                total_steps=total_steps,
                pct_start=warmup_steps / total_steps,
            )

        elif schedule_type == "step":
            return StepLR(self.optimizer, step_size=kwargs["step_size"], gamma=kwargs["gamma"])

        elif schedule_type == "exponential":
            return ExponentialLR(self.optimizer, gamma=kwargs["gamma"])

        elif schedule_type == "constant_with_warmup":
            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                return 1.0
            return LambdaLR(self.optimizer, lr_lambda)

        elif schedule_type == "polynomial":
            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return max(min_lr / kwargs["max_lr"], (1.0 - progress) ** kwargs["power"])
            return LambdaLR(self.optimizer, lr_lambda)

        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")

    def step(self, *args, **kwargs):
        """Step the scheduler."""
        self._scheduler.step(*args, **kwargs)

    def get_last_lr(self) -> List[float]:
        """Get the last computed learning rates."""
        return self._scheduler.get_last_lr()

    def state_dict(self) -> dict:
        """Get scheduler state."""
        return self._scheduler.state_dict()

    def load_state_dict(self, state: dict):
        """Restore scheduler state."""
        self._scheduler.load_state_dict(state)
