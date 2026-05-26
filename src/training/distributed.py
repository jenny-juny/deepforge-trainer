"""
Distributed training support for multi-GPU environments.

Supports PyTorch DDP with NCCL backend, optimized for AMD ROCm and MI300X.
"""

import os
from typing import Optional, Dict, Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from loguru import logger

from src.training.trainer import Trainer, TrainingState


class DistributedTrainer:
    """
    Multi-GPU distributed trainer using PyTorch DDP.

    Optimized for:
    - NVIDIA GPUs with NCCL backend
    - AMD Instinct MI300X with ROCm NCCL backend
    - Automatic GPU assignment and process group management
    """

    def __init__(
        self,
        model: nn.Module,
        world_size: int = 1,
        rank: int = 0,
        local_rank: int = 0,
        backend: str = "nccl",
        master_addr: str = "127.0.0.1",
        master_port: str = "12355",
        mixed_precision: bool = False,
        find_unused_parameters: bool = False,
        gradient_bucket_size_mb: int = 25,
        **trainer_kwargs,
    ):
        self.world_size = world_size
        self.rank = rank
        self.local_rank = local_rank
        self.backend = backend
        self._initialized = False

        # Store config for deferred initialization
        self._model = model
        self._mixed_precision = mixed_precision
        self._find_unused_parameters = find_unused_parameters
        self._gradient_bucket_size_mb = gradient_bucket_size_mb
        self._trainer_kwargs = trainer_kwargs

    def setup(self):
        """Initialize the distributed process group."""
        if self._initialized:
            return

        if self.world_size > 1 and not dist.is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "12355")

            dist.init_process_group(
                backend=self.backend,
                rank=self.rank,
                world_size=self.world_size,
            )
            torch.cuda.set_device(self.local_rank)
            self._initialized = True
            logger.info(
                f"Initialized process group: rank={self.rank}/{self.world_size}, "
                f"backend={self.backend}, local_rank={self.local_rank}"
            )

        # Wrap model with DDP
        device = torch.device(f"cuda:{self.local_rank}")
        self._model = self._model.to(device)

        if self.world_size > 1:
            self._model = DDP(
                self._model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=self._find_unused_parameters,
                gradient_as_bucket_view=True,
                static_graph=False,
            )

        logger.info(f"Model placed on device {device}, DDP wrapping complete")

    def fit(
        self,
        train_dataset,
        val_dataset=None,
        epochs: int = 10,
        batch_size: int = 32,
        max_steps: Optional[int] = None,
        num_workers: int = 4,
    ) -> TrainingState:
        """
        Run distributed training.

        Args:
            train_dataset: Training dataset
            val_dataset: Optional validation dataset
            epochs: Number of training epochs
            batch_size: Batch size per GPU
            max_steps: Optional maximum total steps
            num_workers: DataLoader workers per GPU
        """
        self.setup()

        # Create distributed samplers
        train_sampler = None
        if self.world_size > 1:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
            )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

        val_loader = None
        if val_dataset is not None:
            val_sampler = None
            if self.world_size > 1:
                val_sampler = DistributedSampler(
                    val_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False
                )
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                sampler=val_sampler,
                shuffle=(val_sampler is None),
                num_workers=num_workers,
                pin_memory=True,
            )

        # Create base trainer
        trainer = Trainer(
            model=self._model,
            **self._trainer_kwargs,
        )

        # Use the device matching this process
        trainer.device = torch.device(f"cuda:{self.local_rank}")
        trainer.model = self._model

        return trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=epochs,
            max_steps=max_steps,
        )

    def cleanup(self):
        """Clean up distributed process group."""
        if self._initialized and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
            self._initialized = False
            logger.info("Distributed process group destroyed")

    @staticmethod
    def is_distributed() -> bool:
        """Check if running in distributed mode."""
        return dist.is_available() and dist.is_initialized()

    @staticmethod
    def get_rank() -> int:
        """Get the rank of the current process."""
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return 0

    @staticmethod
    def get_world_size() -> int:
        """Get the total number of processes."""
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

    @property
    def is_main_process(self) -> bool:
        """Check if this is the main (rank 0) process."""
        return self.rank == 0


def launch_distributed(
    fn,
    world_size: int = 4,
    backend: str = "nccl",
    master_addr: str = "127.0.0.1",
    master_port: str = "12355",
    **kwargs,
):
    """
    Launch a function across multiple processes.

    Convenience wrapper for torch.multiprocessing.spawn.
    """
    import torch.multiprocessing as mp

    mp.spawn(
        fn,
        args=(world_size, backend, master_addr, master_port),
        nprocs=world_size,
        join=True,
    )
