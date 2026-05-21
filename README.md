# DeepForge Trainer

A distributed model training and fine-tuning framework for industrial ML workloads. DeepForge Trainer provides robust infrastructure for training large models across multiple GPUs, with first-class support for AMD ROCm and MI300X accelerators.

## Features

- **Multi-GPU Distributed Training**: Scale training across multiple GPUs with data-parallel and model-parallel strategies
- **AMD ROCm Support**: Native support for AMD Instinct MI300X and other ROCm-compatible accelerators
- **Mixed Precision Training**: FP16 and BF16 mixed precision with automatic loss scaling
- **Hyperparameter Optimization**: Automated search with Bayesian optimization and random search
- **Experiment Tracking**: Integrated with Weights & Biases for full experiment lineage
- **Model Export**: Export trained models to ONNX, quantize for edge deployment
- **Checkpoint Management**: Robust checkpointing with automatic resumption
- **Edge-Ready Models**: Produce compact, optimized models for edge deployment

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your configuration
python -m src.main
```

## AMD ROCm Setup

DeepForge Trainer is optimized for AMD Instinct MI300X GPUs running ROCm 6.x. See [docs/AMD_ROCM.md](docs/AMD_ROCM.md) for detailed setup instructions.

## Multi-GPU Training

```python
from src.training.distributed import DistributedTrainer

trainer = DistributedTrainer(
    model=my_model,
    world_size=4,
    backend="nccl",
    mixed_precision=True
)
trainer.fit(train_dataset, epochs=100)
```

## Configuration

All settings can be configured via environment variables or config files in `configs/`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full configuration reference.

## Project Structure

```
deepforge-trainer/
├── src/
│   ├── api/          # FastAPI REST endpoints
│   ├── data/         # Dataset and dataloader utilities
│   ├── db/           # Database models and connections
│   ├── export/       # Model export and optimization
│   ├── models/       # SQLAlchemy ORM models
│   ├── monitoring/   # Metrics and experiment tracking
│   ├── training/     # Core training loop and distributed training
│   ├── tuning/       # Hyperparameter search and scheduling
│   └── services/     # Business logic layer
├── tests/            # Test suite
├── configs/          # Training configuration files
└── docs/             # Documentation
```

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md)
- [Training Guide](docs/TRAINING.md)
- [AMD ROCm Guide](docs/AMD_ROCM.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License - see [LICENSE](LICENSE) for details.
