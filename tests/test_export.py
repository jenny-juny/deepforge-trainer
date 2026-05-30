import pytest
from src.export.onnx_export import ONNXExporter
from src.export.quantize import ModelQuantizer

class TestExporter:
    def test_init(self):
        e = ONNXExporter()
        assert e is not None

class TestQuantizer:
    def test_init(self):
        q = ModelQuantizer()
        assert q is not None
