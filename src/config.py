"""
Centralized configuration management for DeepForge Trainer.

Loads settings from environment variables and .env files with validation.
"""

from typing import Optional, List
from pydantic_settings import BaseSettings
from pydantic import Field


class DatabaseSettings(BaseSettings):
    """Database connection configuration."""
    url: str = Field(default="postgresql://deepforge:secret@localhost:5432/deepforge", alias="DATABASE_URL")
    pool_size: int = Field(default=20, alias="DATABASE_POOL_SIZE")
    max_overflow: int = Field(default=10, alias="DATABASE_MAX_OVERFLOW")
    echo: bool = False

    model_config = {"env_prefix": ""}


class TrainingSettings(BaseSettings):
    """Training configuration."""
    default_backend: str = Field(default="nccl", alias="DEFAULT_BACKEND")
    default_world_size: int = Field(default=4, alias="DEFAULT_WORLD_SIZE")
    mixed_precision: bool = Field(default=True, alias="MIXED_PRECISION")
    gradient_accumulation_steps: int = Field(default=4, alias="GRADIENT_ACCUMULATION_STEPS")
    max_seq_length: int = Field(default=2048, alias="MAX_SEQ_LENGTH")
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    batch_size: int = 32
    num_workers: int = 4

    model_config = {"env_prefix": ""}


class CheckpointSettings(BaseSettings):
    """Checkpoint configuration."""
    checkpoint_dir: str = Field(default="./checkpoints", alias="CHECKPOINT_DIR")
    checkpoint_every_n_steps: int = Field(default=1000, alias="CHECKPOINT_EVERY_N_STEPS")
    checkpoint_keep_last: int = Field(default=5, alias="CHECKPOINT_KEEP_LAST")

    model_config = {"env_prefix": ""}


class ExportSettings(BaseSettings):
    """Model export configuration."""
    export_dir: str = Field(default="./exports", alias="EXPORT_DIR")
    onnx_opset_version: int = Field(default=17, alias="ONNX_OPSET_VERSION")
    quantize_enabled: bool = Field(default=True, alias="QUANTIZE_ENABLED")

    model_config = {"env_prefix": ""}


class WandbSettings(BaseSettings):
    """Weights & Biases configuration."""
    project: str = Field(default="deepforge-trainer", alias="WANDB_PROJECT")
    entity: Optional[str] = Field(default=None, alias="WANDB_ENTITY")
    api_key: Optional[str] = Field(default=None, alias="WANDB_API_KEY")
    mode: str = Field(default="online", alias="WANDB_MODE")

    model_config = {"env_prefix": ""}


class AppSettings(BaseSettings):
    """Application settings."""
    app_name: str = Field(default="DeepForge Trainer", alias="APP_NAME")
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    workers: int = Field(default=4, alias="WORKERS")
    api_key: str = Field(default="change-me-in-production", alias="API_KEY")
    secret_key: str = Field(default="change-me-in-production", alias="SECRET_KEY")

    model_config = {"env_prefix": ""}


class Settings(BaseSettings):
    """Root settings container."""
    app: AppSettings = AppSettings()
    database: DatabaseSettings = DatabaseSettings()
    training: TrainingSettings = TrainingSettings()
    checkpoint: CheckpointSettings = CheckpointSettings()
    export: ExportSettings = ExportSettings()
    wandb: WandbSettings = WandbSettings()


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()
