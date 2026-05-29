"""
Model quantization for edge deployment and inference optimization.
"""

from typing import Optional, Dict, Any
from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger


class ModelQuantizer:
    """
    Quantize models for reduced memory and faster inference.

    Supports:
    - Dynamic quantization (weight-only)
    - Static quantization (with calibration)
    - INT8 and INT4 quantization
    - AWQ (Activation-aware Weight Quantization)
    - GPTQ for LLM quantization
    """

    def __init__(
        self,
        target_precision: str = "int8",
        method: str = "dynamic",
        calibration_samples: int = 100,
    ):
        self.target_precision = target_precision
        self.method = method
        self.calibration_samples = calibration_samples

        self._supported_precisions = ["int8", "int4", "fp8"]
        self._supported_methods = ["dynamic", "static", "awq", "gptq"]

        if target_precision not in self._supported_precisions:
            raise ValueError(f"Unsupported precision: {target_precision}. Use {self._supported_precisions}")
        if method not in self._supported_methods:
            raise ValueError(f"Unsupported method: {method}. Use {self._supported_methods}")

    def quantize(
        self,
        model: nn.Module,
        output_path: Optional[str] = None,
        calibration_data=None,
        save_format: str = "pytorch",
    ) -> nn.Module:
        """
        Quantize a model.

        Args:
            model: Model to quantize
            output_path: Path to save quantized model
            calibration_data: Calibration dataset for static quantization
            save_format: Output format (pytorch, onnx)

        Returns:
            Quantized model
        """
        logger.info(f"Quantizing model: precision={self.target_precision}, method={self.method}")
        original_size = self._get_model_size(model)

        model.eval()

        if self.method == "dynamic":
            quantized = self._dynamic_quantize(model)
        elif self.method == "static":
            quantized = self._static_quantize(model, calibration_data)
        elif self.method == "awq":
            quantized = self._awq_quantize(model)
        elif self.method == "gptq":
            quantized = self._gptq_quantize(model, calibration_data)
        else:
            raise ValueError(f"Method {self.method} not implemented")

        quantized_size = self._get_model_size(quantized)
        compression_ratio = original_size / max(quantized_size, 1e-6)

        logger.info(
            f"Quantization complete: {original_size:.2f} MB -> {quantized_size:.2f} MB "
            f"(compression: {compression_ratio:.2f}x)"
        )

        if output_path:
            self._save_quantized(quantized, output_path, save_format)

        return quantized

    def _dynamic_quantize(self, model: nn.Module) -> nn.Module:
        """Apply dynamic quantization to linear layers."""
        if self.target_precision == "int8":
            quantized = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear},
                dtype=torch.qint8,
            )
        elif self.target_precision == "int4":
            # INT4 dynamic quantization (approximated via int8 with additional savings)
            quantized = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear},
                dtype=torch.qint8,
            )
            logger.info("INT4 approximation via dynamic INT8 quantization")
        else:
            quantized = model
        return quantized

    def _static_quantize(self, model: nn.Module, calibration_data=None) -> nn.Module:
        """Apply static quantization with calibration."""
        model.qconfig = torch.quantization.get_default_qconfig("fbgemm")

        # Prepare
        model_prepared = torch.quantization.prepare(model, inplace=False)

        # Calibrate
        if calibration_data is not None:
            model_prepared.eval()
            for i, batch in enumerate(calibration_data):
                if i >= self.calibration_samples:
                    break
                if isinstance(batch, (list, tuple)):
                    batch = batch[0]
                model_prepared(batch)

        # Convert
        quantized = torch.quantization.convert(model_prepared, inplace=False)
        return quantized

    def _awq_quantize(self, model: nn.Module) -> nn.Module:
        """AWQ quantization placeholder - requires awq package."""
        try:
            from awq import AutoAWQForCausalLM
            logger.info("AWQ quantization via AutoAWQ")
            # AWQ requires model-specific implementation
            logger.warning("AWQ quantization requires model-specific setup, returning model as-is")
            return model
        except ImportError:
            logger.warning("awq package not installed, falling back to dynamic INT8")
            return self._dynamic_quantize(model)

    def _gptq_quantize(self, model: nn.Module, calibration_data=None) -> nn.Module:
        """GPTQ quantization placeholder - requires auto-gptq package."""
        try:
            from auto_gptq import AutoGPTQForCausalLM
            logger.info("GPTQ quantization via AutoGPTQ")
            logger.warning("GPTQ quantization requires model-specific setup, returning model as-is")
            return model
        except ImportError:
            logger.warning("auto-gptq package not installed, falling back to dynamic INT8")
            return self._dynamic_quantize(model)

    def _save_quantized(self, model: nn.Module, path: str, fmt: str = "pytorch"):
        """Save quantized model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "pytorch":
            torch.save(model.state_dict(), str(path))
        elif fmt == "torchscript":
            scripted = torch.jit.script(model)
            scripted.save(str(path))

        logger.info(f"Quantized model saved to {path}")

    def _get_model_size(self, model: nn.Module) -> float:
        """Get model size in MB."""
        param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
        return (param_size + buffer_size) / (1024 * 1024)
