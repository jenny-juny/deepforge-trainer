import pytest
from src.monitoring.metrics import TrainingMetrics

class TestMetrics:
    def test_record(self):
        m = TrainingMetrics()
        m.record("loss", 0.5)
        m.record("loss", 0.3)
        assert m.get_latest("loss") == 0.3
        assert len(m.get_history("loss")) == 2

    def test_summary(self):
        m = TrainingMetrics()
        for v in [0.5, 0.3, 0.1]: m.record("loss", v)
        s = m.get_summary()
        assert s["loss"]["count"] == 3
        assert s["loss"]["min"] == 0.1
