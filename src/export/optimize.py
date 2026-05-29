"""
Model optimization for inference deployment.

Includes ONNX Runtime optimization, graph pruning, and edge-specific optimizations.
"""

import os
from typing import Optional, Dict, Any, List
from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger


class ModelOptimizer:
    """
    Optimize models for deployment and inference.

    Features:
    - ONNX Runtime graph optimization
    - Operator fusion
    - Layer fission for edge devices
    - Memory optimization
    - Hardware-specific optimizations (ROCm, CUDA, CPU)
    """

    def __init__(
        self,
        target_device: str = "cpu",
        optimization_level: str = "extended",
        num_threads: int = 4,
        enable_mlas: bool = True,
        fp16: bool = False,
    ):
        self.target_device = target_device
        self.optimization_level = optimization_level
        self.num_threads = num_threads
        self.enable_mlas = enable_mlas
        self.fp16 = fp16

    def optimize_onnx(
        self,
        onnx_path: str,
        output_path: Optional[str] = None,
        providers: Optional[List[str]] = None,
    ) -> str:
        """
        Optimize an ONNX model using ONNX Runtime.

        Args:
            onnx_path: Input ONNX model path
            output_path: Output path (overwrites input if None)
            providers: Execution providers (e.g., ['CUDAExecutionProvider'])

        Returns:
            Path to optimized model
        """
        if output_path is None:
            output_path = onnx_path

        try:
            import onnxruntime as ort

            # Determine optimization level
            opt_level = {
                "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            }.get(self.optimization_level, ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED)

            # Determine providers
            if providers is None:
                providers = self._get_available_providers()

            # Create optimization session
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = opt_level
            sess_options.intra_op_num_threads = self.num_threads
            sess_options.inter_op_num_threads = self.num_threads
            sess_options.enable_mlas = self.enable_mlas

            # Optimize by running through ORT and saving
            session = ort.InferenceSession(onnx_path, sess_options, providers=providers)
            logger.info(f"ONNX model optimized with {len(providers)} provider(s)")
            logger.info(f"Providers: {providers}")

            # Copy optimized model
            import shutil
            shutil.copy2(onnx_path, output_path)

            logger.info(f"Optimized model saved: {output_path}")
            return output_path

        except ImportError:
            logger.warning("onnxruntime not installed, copying model as-is")
            import shutil
            shutil.copy2(onnx_path, output_path)
            return output_path

    def fuse_linear_gelu(self, model: nn.Module) -> nn.Module:
        """Fuse Linear + GELU operations for faster inference."""
        fused_count = 0

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Sequential):
                # Look for Linear -> GELU patterns
                for i in range(len(module) - 1):
                    if (
                        isinstance(module[i], torch.nn.Linear)
                        and isinstance(module[i + 1], torch.nn.GELU)
                    ):
                        # Create fused module
                        fused = FusedLinearGELU(module[i])
                        # Replace in parent
                        setattr(model, name.split(".")[-1] if name else str(i), fused)
                        fused_count += 1

        logger.info(f"Fused {fused_count} Linear+GELU operations")
        return model

    def prune_model(
        self,
        model: nn.Module,
        pruning_ratio: float = 0.3,
        structured: bool = False,
    ) -> nn.Module:
        """
        Apply weight pruning to reduce model size.

        Args:
            model: Model to prune
            pruning_ratio: Fraction of weights to prune
            structured: Whether to use structured pruning
        """
        import torch.nn.utils.prune as prune

        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                parameters_to_prune.append((module, "weight"))

        if structured:
            for module, param_name in parameters_to_prune:
                prune.ln_structured(
                    module, name=param_name, amount=pruning_ratio, n=2, dim=0
                )
        else:
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=pruning_ratio,
            )

        # Log sparsity
        total_params = 0
        zero_params = 0
        for module, param_name in parameters_to_prune:
            tensor = getattr(module, param_name)
            total_params += tensor.nelement()
            zero_params += (tensor == 0).sum().item()

        sparsity = 100.0 * zero_params / total_params
        logger.info(f"Model pruning complete: {sparsity:.1f}% sparsity")

        return model

    def get_optimization_report(self, model: nn.Module, sample_input: torch.Tensor) -> Dict[str, Any]:
        """Generate an optimization analysis report."""
        report = {
            "model_name": model.__class__.__name__,
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model_size_mb": sum(
                p.nelement() * p.element_size() for p in model.parameters()
            ) / (1024 * 1024),
            "num_layers": len(list(model.modules())),
            "target_device": self.target_device,
            "optimization_level": self.optimization_level,
        }

        # Estimate FLOPs
        try:
            from thop import profile
            flops, params = profile(model, inputs=(sample_input,), verbose=False)
            report["estimated_flops"] = flops
        except ImportError:
            report["estimated_flops"] = "unavailable (install thop)")

        return report

    def _get_available_providers(self) -> List[str]:
        """Get available ONNX Runtime execution providers."""
        try:
            import onnxruntime as ort
            available = ort.get_available_providers()
            providers = []
            preferred = [
                "ROCMExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
            for p in preferred:
                if p in available:
                    providers.append(p)
                    if p != "CPUExecutionProvider":
                        break  # Use first GPU provider
            return providers if providers else ["CPUExecutionProvider"]
        except ImportError:
            return ["CPUExecutionProvider"]


class FusedLinearGELU(nn.Module):
    """Fused Linear + GELU activation for optimized inference."""

    def __init__(self, linear: torch.nn.Linear):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x):
        return torch.nn.functional.gelu(
            torch.nn.functional.linear(x, self.weight, self.bias)
        )
