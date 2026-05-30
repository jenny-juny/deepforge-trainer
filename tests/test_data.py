import pytest, numpy as np
from src.data.dataset import IndustrialDataset
from src.data.augmentation import create_standard_augmentation, random_flip, random_noise

class TestDataset:
    def test_load(self):
        ds = IndustrialDataset("dummy", "classification")
        data, labels = ds.load()
        assert len(data) == 1000
        assert len(labels) == 1000

    def test_split(self):
        ds = IndustrialDataset("dummy")
        ds.load()
        (train_x, train_y), (val_x, val_y) = ds.split(0.8)
        assert len(train_x) == 800
        assert len(val_x) == 200

class TestAugmentation:
    def test_pipeline(self):
        pipe = create_standard_augmentation()
        data = np.random.rand(3, 224, 224).astype(np.float32)
        result = pipe(data)
        assert result.shape == data.shape
