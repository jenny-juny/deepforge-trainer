"""
Early stopping implementation for training convergence monitoring.
"""

import math
from typing import Optional, Callable
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class EarlyStoppingState:
    """Tracks early stopping state."""
    best_value: float = float("inf")
    best_step: int = 0
    num_bad_steps: int = 0
    is_triggered: bool = False
    history: list = field(default_factory=list)


class EarlyStopping:
    """
    Early stopping with multiple patience strategies.

    Supports:
    - Standard patience-based stopping
    - Relative improvement threshold
    - Cooldown periods
    - Delta-based minimum improvement
    - Plateau detection
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        relative_delta: float = 0.0,
        cooldown: int = 0,
        higher_is_better: bool = False,
        min_steps: int = 0,
        mode: str = "standard",  # standard, plateau
        plateau_threshold: float = 1e-4,
        plateau_patience: int = 5,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.relative_delta = relative_delta
        self.cooldown = cooldown
        self.higher_is_better = higher_is_better
        self.min_steps = min_steps
        self.mode = mode
        self.plateau_threshold = plateau_threshold
        self.plateau_patience = plateau_patience

        self._state = EarlyStoppingState()
        self._comparison_fn = (
            (lambda current, best: current > best + min_delta)
            if higher_is_better
            else (lambda current, best: current < best - min_delta)
        )
        self._cooldown_counter = 0

    def step(self, value: float, step: Optional[int] = None) -> bool:
        """
        Check if training should stop.

        Args:
            value: Current metric value
            step: Current training step

        Returns:
            True if training should stop
        """
        self._state.history.append(value)

        # Don't trigger before minimum steps
        if step is not None and step < self.min_steps:
            return False

        # Cooldown period
        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1
            return False

        if self.mode == "plateau":
            return self._check_plateau(value, step)

        # Standard early stopping
        if self._comparison_fn(value, self._state.best_value):
            self._state.best_value = value
            self._state.best_step = step or len(self._state.history)
            self._state.num_bad_steps = 0
            logger.debug(f"New best: {value:.6f} at step {self._state.best_step}")
        else:
            self._state.num_bad_steps += 1
            logger.debug(
                f"No improvement: {self._state.num_bad_steps}/{self.patience} "
                f"(current={value:.6f}, best={self._state.best_value:.6f})"
            )

            if self._state.num_bad_steps >= self.patience:
                self._state.is_triggered = True
                self._cooldown_counter = self.cooldown
                logger.info(
                    f"Early stopping triggered at step {step}: "
                    f"no improvement for {self.patience} steps"
                )
                return True

        return False

    def _check_plateau(self, value: float, step: Optional[int]) -> bool:
        """Check for plateau-based early stopping."""
        if len(self._state.history) < self.plateau_patience + 1:
            return False

        recent = self._state.history[-(self.plateau_patience + 1):]
        improvement = abs(recent[-1] - recent[0])
        avg_improvement = improvement / len(recent)

        if avg_improvement < self.plateau_threshold:
            self._state.num_bad_steps += 1
            if self._state.num_bad_steps >= self.plateau_patience:
                self._state.is_triggered = True
                logger.info(f"Plateau detected at step {step}, stopping")
                return True
        else:
            self._state.num_bad_steps = 0

        # Update best
        if self._comparison_fn(value, self._state.best_value):
            self._state.best_value = value
            self._state.best_step = step or len(self._state.history)

        return False

    @property
    def state(self) -> EarlyStoppingState:
        return self._state

    def reset(self):
        """Reset early stopping state."""
        self._state = EarlyStoppingState()
        self._cooldown_counter = 0
        logger.debug("Early stopping reset")

    def state_dict(self) -> dict:
        """Get serializable state."""
        return {
            "best_value": self._state.best_value,
            "best_step": self._state.best_step,
            "num_bad_steps": self._state.num_bad_steps,
            "is_triggered": self._state.is_triggered,
        }

    def load_state_dict(self, state: dict):
        """Restore from serialized state."""
        self._state.best_value = state.get("best_value", float("inf"))
        self._state.best_step = state.get("best_step", 0)
        self._state.num_bad_steps = state.get("num_bad_steps", 0)
        self._state.is_triggered = state.get("is_triggered", False)
