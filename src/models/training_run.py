"""
Training Run model - tracks individual training executions.
"""

import enum
import uuid
from datetime import datetime
from sqlalchemy import String, Text, Enum, DateTime, Float, Integer, JSON, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from src.db.database import Base


class TrainingRunStatus(str, enum.Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TrainingRun(Base):
    """Tracks a single training execution with its metrics and configuration."""

    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    run_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[TrainingRunStatus] = mapped_column(
        Enum(TrainingRunStatus), default=TrainingRunStatus.PENDING
    )

    # Configuration
    config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    hyperparameters: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Training progress
    current_epoch: Mapped[int] = mapped_column(Integer, default=0)
    total_epochs: Mapped[int] = mapped_column(Integer, default=0)
    current_step: Mapped[int] = mapped_column(Integer, default=0)
    total_steps: Mapped[int] = mapped_column(Integer, default=0)

    # Metrics
    train_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    learning_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    best_metric: Mapped[float | None] = mapped_column(Float, nullable=True)
    metric_history: Mapped[list | None] = mapped_column(JSON, nullable=True)

    # Hardware
    num_gpus: Mapped[int] = mapped_column(Integer, default=1)
    gpu_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    mixed_precision: Mapped[bool] = mapped_column(default=False)
    backend: Mapped[str] = mapped_column(String(50), default="nccl")

    # Timing
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Checkpoint
    last_checkpoint_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    checkpoint_count: Mapped[int] = mapped_column(Integer, default=0)

    # Error tracking
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_traceback: Mapped[str | None] = mapped_column(Text, nullable=True)

    # External tracking
    wandb_run_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(100), nullable=True)

    # Foreign keys
    experiment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("experiments.id"), nullable=False
    )

    # Relationships
    experiment = relationship("Experiment", back_populates="training_runs")

    def __repr__(self) -> str:
        return f"<TrainingRun(id={self.id}, status={self.status}, step={self.current_step}/{self.total_steps})>"

    @property
    def progress_percent(self) -> float:
        """Calculate training progress as percentage."""
        if self.total_steps == 0:
            return 0.0
        return (self.current_step / self.total_steps) * 100.0
