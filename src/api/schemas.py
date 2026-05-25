"""
Pydantic schemas for API request/response validation.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


# ---- Experiment Schemas ----

class ExperimentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    project: str = "default"
    config: Optional[Dict[str, Any]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None


class ExperimentUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    status: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None


class ExperimentResponse(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    status: str
    project: str
    config: Optional[Dict[str, Any]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    tags: Optional[List[str]] = None
    best_metric: Optional[float] = None
    metric_name: Optional[str] = None
    num_gpus: int
    gpu_type: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


# ---- Training Run Schemas ----

class TrainingRunCreate(BaseModel):
    experiment_id: str
    run_name: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    hyperparameters: Optional[Dict[str, Any]] = None
    total_epochs: int = 10
    total_steps: int = 10000
    num_gpus: int = 1
    gpu_type: Optional[str] = None
    mixed_precision: bool = False
    backend: str = "nccl"


class TrainingRunUpdate(BaseModel):
    status: Optional[str] = None
    current_epoch: Optional[int] = None
    current_step: Optional[int] = None
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    learning_rate: Optional[float] = None
    error_message: Optional[str] = None


class TrainingRunResponse(BaseModel):
    id: str
    experiment_id: str
    run_name: Optional[str] = None
    status: str
    config: Optional[Dict[str, Any]] = None
    current_epoch: int
    total_epochs: int
    current_step: int
    total_steps: int
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    learning_rate: Optional[float] = None
    best_metric: Optional[float] = None
    num_gpus: int
    mixed_precision: bool
    backend: str
    progress_percent: float
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_seconds: Optional[float] = None

    model_config = {"from_attributes": True}


# ---- Model Artifact Schemas ----

class ModelArtifactCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    storage_path: str
    storage_type: str = "local"
    format: str = "pytorch"
    framework: str = "pytorch"
    precision: str = "fp32"
    experiment_id: Optional[str] = None
    tags: Optional[List[str]] = None
    metadata_json: Optional[Dict[str, Any]] = None


class ModelArtifactResponse(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    storage_path: str
    storage_type: str
    format: str
    framework: str
    precision: str
    file_size_bytes: Optional[int] = None
    eval_metrics: Optional[Dict[str, Any]] = None
    model_params: Optional[int] = None
    tags: Optional[List[str]] = None
    created_at: datetime

    model_config = {"from_attributes": True}


# ---- Export Schemas ----

class ExportRequest(BaseModel):
    model_artifact_id: str
    target_format: str = "onnx"
    quantize: bool = False
    quantization_method: str = "dynamic"  # dynamic, static, awq
    target_precision: str = "int8"
    optimize_for_edge: bool = False
    opset_version: int = 17


class ExportResponse(BaseModel):
    export_id: str
    status: str
    source_format: str
    target_format: str
    output_path: Optional[str] = None
    file_size_bytes: Optional[int] = None
    created_at: datetime


# ---- Training Config Schema ----

class TrainingConfigRequest(BaseModel):
    """Full training configuration for a new training job."""
    experiment_name: str
    model_name: str
    dataset_path: str
    num_gpus: int = 1
    gpu_type: Optional[str] = None
    backend: str = "nccl"
    mixed_precision: bool = True
    batch_size: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 10
    max_steps: Optional[int] = None
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    checkpoint_dir: Optional[str] = None
    log_every_n_steps: int = 100
    eval_every_n_steps: int = 1000
    early_stopping_patience: Optional[int] = None
    hpo_enabled: bool = False
    hpo_n_trials: int = 50
    tags: Optional[List[str]] = None
