"""
Mixed precision training manager.

Supports FP16 and BF16 mixed precision with automatic loss scaling.
Optimized for both NVIDIA and AMD ROCm GPUs.
"""

from typing import Optional, Callable
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from loguru import logger


class MixedPrecisionManager:
    """
    Manages mixed precision training with automatic loss scaling.

    Supports:
    - FP16 with dynamic loss scaling (NVIDIA & AMD)
    - BF16 without loss scaling (preferred on MI300X)
    - Automatic device detection and fallback
    """

    def __init__(
        self,
        enabled: bool = True,
        dtype: str = "fp16",
        init_scale: float = 2**16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        enabled_cudnn_benchmark: bool = True,
    ):
        self.enabled = enabled
        self.dtype_str = dtype
        self._device_type = "cuda"

        # Determine torch dtype
        if dtype == "fp16":
            self.torch_dtype = torch.float16
        elif dtype == "bf16":
            self.torch_dtype = torch.bfloat16
        elif dtype == "fp32":
            self.torch_dtype = torch.float32
            self.enabled = False
        else:
            raise ValueError(f"Unsupported dtype: {dtype}. Use fp16, bf16, or fp32.")

        # GradScaler (only for fp16)
        self.scaler = None
        if self.enabled and dtype == "fp16":
            self.scaler = GradScaler(
                init_scale=init_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor,
                growth_interval=growth_interval,
            )
            logger.info(f"Mixed precision enabled: {dtype} with dynamic loss scaling")

        # Enable cuDNN benchmark
        if enabled_cudnn_benchmark:
            torch.backends.cudnn.benchmark = True

        # Check ROCm and warn if bf16 not well supported
        self._check_hardware()

    def _check_hardware(self):
        """Check hardware capabilities and log recommendations."""
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, mixed precision will be disabled")
            self.enabled = False
            return

        device_name = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
        logger.info(f"GPU: {device_name}, Compute Capability: {capability[0]}.{capability[1]}")

        if "AMD" in device_name or "MI" in device_name:
            logger.info("AMD ROCm GPU detected - BF16 recommended for MI300X")
            if self.dtype_str == "fp16":
                logger.warning("Consider using BF16 instead of FP16 on AMD GPUs for better performance")

    @contextmanager
    def autocast_context(self):
        """Context manager for automatic mixed precision forward pass."""
        if self.enabled:
            with autocast(device_type=self._device_type, dtype=self.torch_dtype):
                yield
        else:
            yield

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Scale loss for backward pass (FP16 only)."""
        if self.scaler is not None:
            return self.scaler.scale_loss(loss)
        return loss

    def backward(self, loss: torch.Tensor):
        """Perform scaled backward pass."""
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def unscale_optimizer(self, optimizer: torch.optim.Optimizer):
        """Unscale gradients before clipping."""
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer):
        """Perform optimizer step with scaler."""
        if self.scaler is not None:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()

    def clip_grad_norm(
        self, parameters, max_norm: float, norm_type: float = 2.0
    ) -> torch.Tensor:
        """Clip gradients with proper unscaling."""
        if self.scaler is not None:
            # Gradients must be unscaled before clipping
            self.scaler.unscale_(
                torch.optim.SGD(parameters, lr=0)  # dummy optimizer
            )
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)

    def get_scaler_status(self) -> dict:
        """Get current status of the gradient scaler."""
        if self.scaler is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "scale": self.scaler.get_scale(),
            "growth_factor": self.scaler.get_growth_factor(),
            "backoff_factor": self.scaler.get_backoff_factor(),
        }

    def state_dict(self) -> dict:
        """Get serializable state."""
        state = {
            "enabled": self.enabled,
            "dtype": self.dtype_str,
        }
        if self.scaler is not None:
            state["scaler"] = self.scaler.state_dict()
        return state

    def load_state_dict(self, state: dict):
        """Restore from serialized state."""
        self.enabled = state.get("enabled", self.enabled)
        if self.scaler is not None and "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
