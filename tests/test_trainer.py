import pytest
from src.training.trainer import Trainer, TrainingConfig

class TestTrainer:
    def test_config(self):
        cfg = TrainingConfig(epochs=10, batch_size=32, learning_rate=0.001)
        assert cfg.epochs == 10
        assert cfg.batch_size == 32

    def test_trainer_init(self):
        cfg = TrainingConfig(epochs=5, batch_size=16, learning_rate=0.01)
        t = Trainer(cfg)
        assert t._config.epochs == 5
