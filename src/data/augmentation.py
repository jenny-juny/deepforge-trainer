from typing import Callable, List
import numpy as np, structlog

logger = structlog.get_logger()

class AugmentationPipeline:
    def __init__(self):
        self._transforms: List[Callable] = []

    def add(self, fn: Callable):
        self._transforms.append(fn)
        return self

    def __call__(self, data: np.ndarray) -> np.ndarray:
        for fn in self._transforms:
            data = fn(data)
        return data

def random_flip(prob: float = 0.5):
    def fn(data: np.ndarray) -> np.ndarray:
        if np.random.random() < prob:
            return np.flip(data, axis=-1).copy()
        return data
    return fn

def random_noise(std: float = 0.01):
    def fn(data: np.ndarray) -> np.ndarray:
        return data + np.random.normal(0, std, data.shape).astype(np.float32)
    return fn

def random_crop(size: int = 200):
    def fn(data: np.ndarray) -> np.ndarray:
        h, w = data.shape[-2], data.shape[-1]
        y = np.random.randint(0, max(0, h - size))
        x = np.random.randint(0, max(0, w - size))
        return data[..., y:y+size, x:x+size]
    return fn

def create_standard_augmentation():
    return AugmentationPipeline().add(random_flip(0.5)).add(random_noise(0.01))
