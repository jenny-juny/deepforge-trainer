"""
ONNX model export with validation and optimization.
"""

import os
from typing import Optional, Tuple, List
from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger


class ONNXExporter:
    """
    Export PyTorch models to ONNX format.

    Features:
    - Dynamic and static batch size support
    - Input shape validation
    - ONNX graph optimization
    - Model simplification
    - Opset version management
    """

    def __init__(
        self,
        opset_version: int = 17,
        do_constant_folding: bool = True,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        dynamic_axes: Optional[dict] = None,
    ):
        self.opset_version = opset_version
        self.do_constant_folding = do_constant_folding
        self.input_names = input_names or ["input"]
        self.output_names = output_names or ["output"]
        self.dynamic_axes = dynamic_axes or {"input": {0: "batch_size"}, "output": {0: "batch_size"}}

    def export(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        output_path: str,
        verify: bool = True,
        simplify: bool = True,
        dynamic_batch: bool = True,
    ) -> str:
        """
        Export a PyTorch model to ONNX.

        Args:
            model: PyTorch model to export
            sample_input: Sample input tensor for tracing
            output_path: Path for the ONNX file
            verify: Whether to verify the export
            simplify: Whether to simplify the ONNX graph
            dynamic_batch: Whether to support dynamic batch size

        Returns:
            Path to the exported ONNX file
        """
        model.eval()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Prepare dynamic axes
        dynamic_axes = None
        if dynamic_batch:
            dynamic_axes = {}
            for name in self.input_names:
                dynamic_axes[name] = {0: "batch_size"}
            for name in self.output_names:
                dynamic_axes[name] = {0: "batch_size"}

        logger.info(f"Exporting model to ONNX: {output_path}")
        logger.info(f"Opset version: {self.opset_version}, Dynamic batch: {dynamic_batch}")

        # Export
        torch.onnx.export(
            model,
            sample_input,
            str(output_path),
            opset_version=self.opset_version,
            do_constant_folding=self.do_constant_folding,
            input_names=self.input_names,
            output_names=self.output_names,
            dynamic_axes=dynamic_axes,
        )

        # Verify
        if verify:
            self._verify_export(model, sample_input, str(output_path))

        # Simplify
        if simplify:
            self._simplify(str(output_path))

        file_size = os.path.getsize(output_path) / (1024 * 1024)
        logger.info(f"ONNX export complete: {output_path} ({file_size:.2f} MB)")
        return str(output_path)

    def _verify_export(self, model: nn.Module, sample_input: torch.Tensor, onnx_path: str):
        """Verify ONNX export by comparing outputs."""
        try:
            import onnxruntime as ort
            import numpy as np

            # PyTorch output
            with torch.no_grad():
                torch_output = model(sample_input).cpu().numpy()

            # ONNX output
            session = ort.InferenceSession(onnx_path)
            ort_input = {session.get_inputs()[0].name: sample_input.cpu().numpy()}
            ort_output = session.run(None, ort_input)[0]

            # Compare
            max_diff = np.max(np.abs(torch_output - ort_output))
            logger.info(f"ONNX verification: max diff = {max_diff:.2e}")

            if max_diff > 1e-4:
                logger.warning(f"ONNX verification warning: max diff = {max_diff:.2e} > 1e-4")
            else:
                logger.info("ONNX verification passed")

        except ImportError:
            logger.warning("onnxruntime not installed, skipping verification")

    def _simplify(self, onnx_path: str):
        """Simplify the ONNX graph."""
        try:
            import onnx
            from onnxsim import simplify

            model = onnx.load(onnx_path)
            model_simp, check = simplify(model)
            if check:
                onnx.save(model_simp, onnx_path)
                logger.info("ONNX model simplified successfully")
            else:
                logger.warning("ONNX simplification failed validation, keeping original")
        except ImportError:
            logger.warning("onnxsim not installed, skipping simplification")

    def get_model_info(self, onnx_path: str) -> dict:
        """Get information about an ONNX model."""
        try:
            import onnx
            model = onnx.load(onnx_path)
            return {
                "opset_version": model.opset_import[0].version,
                "graph_name": model.graph.name,
                "num_inputs": len(model.graph.input),
                "num_outputs": len(model.graph.output),
                "num_nodes": len(model.graph.node),
                "file_size_mb": os.path.getsize(onnx_path) / (1024 * 1024),
            }
        except Exception as e:
            return {"error": str(e)}
