#!/bin/bash
echo "=== DeepForge Training ==="
echo "Starting distributed training..."
python -m src.training.trainer
echo "=== Training Complete ==="
