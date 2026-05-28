from typing import Dict, Any, Optional
import numpy as np, structlog
from src.data.dataset import IndustrialDataset

logger = structlog.get_logger()

class DataLoader:
    def __init__(self, dataset: IndustrialDataset, batch_size: int = 32, shuffle: bool = True):
        self._dataset = dataset
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._data, self._labels = dataset.load()

    def __iter__(self):
        indices = np.arange(len(self._data))
        if self._shuffle: np.random.shuffle(indices)
        for i in range(0, len(indices), self._batch_size):
            batch_idx = indices[i:i+self._batch_size]
            yield self._data[batch_idx], self._labels[batch_idx]

    def __len__(self):
        return (len(self._data) + self._batch_size - 1) // self._batch_size
