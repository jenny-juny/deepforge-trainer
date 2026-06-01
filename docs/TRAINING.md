# Training Guide

## Quick Start
```python
from src.training.trainer import Trainer, TrainingConfig

config = TrainingConfig(epochs=100, batch_size=32, learning_rate=0.001)
trainer = Trainer(config)
trainer.train(dataset)
```

## Distributed Training
```bash
torchrun --nproc_per_node=4 -m src.training.distributed
```

## Hyperparameter Search
```python
from src.tuning.hyperparameter import HyperparameterSearch
search = HyperparameterSearch(n_trials=50)
best = search.optimize(dataset)
```
