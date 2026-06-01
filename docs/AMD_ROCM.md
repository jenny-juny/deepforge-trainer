# AMD ROCm Support

## Supported Hardware
- AMD Instinct MI300X (192GB HBM3)
- AMD Instinct MI250X (128GB HBM2e)
- AMD Radeon PRO W7900

## Installation
```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
```

## Performance Notes
- MI300X: Up to 2x throughput vs A100 on large models
- FP16 + BF16 mixed precision fully supported
- Multi-GPU scaling near-linear up to 8 GPUs
