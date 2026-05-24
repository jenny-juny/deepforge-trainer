"""
Model Registry - versioned model artifact storage and metadata.
"""

import uuid
from datetime import datetime
from sqlalchemy import String, Text, Float, Integer, JSON, ForeignKey, DateTime, BigInteger
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from src.db.database import Base


class ModelArtifact(Base):
    """A trained model artifact with metadata."""

    __tablename__ = "model_artifacts"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Storage
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    storage_type: Mapped[str] = mapped_column(String(50), default="local")  # local, s3, gcs
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    checksum: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Format info
    format: Mapped[str] = mapped_column(String(50), default="pytorch")  # pytorch, onnx, safe_tensors
    framework: Mapped[str] = mapped_column(String(50), default="pytorch")
    precision: Mapped[str] = mapped_column(String(20), default="fp32")  # fp32, fp16, bf16, int8

    # Metrics
    eval_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    model_params: Mapped[int | None] = mapped_column(BigInteger, nullable=True)

    # Metadata
    tags: Mapped[list | None] = mapped_column(JSON, nullable=True)
    metadata_json: Mapped[dict | None] = mapped_column("metadata", JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # Foreign keys
    experiment_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("experiments.id"), nullable=True
    )

    # Relationships
    experiment = relationship("Experiment", back_populates="model_artifacts")
    versions = relationship("ModelVersion", back_populates="artifact", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<ModelArtifact(id={self.id}, name={self.name}, format={self.format})>"


class ModelVersion(Base):
    """Versioned snapshot of a model artifact."""

    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    tag: Mapped[str | None] = mapped_column(String(100), nullable=True)  # e.g. "production", "staging"

    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    checksum: Mapped[str | None] = mapped_column(String(128), nullable=True)

    changelog: Mapped[str | None] = mapped_column(Text, nullable=True)
    eval_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    is_archived: Mapped[bool] = mapped_column(default=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Foreign keys
    artifact_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("model_artifacts.id"), nullable=False
    )

    # Relationships
    artifact = relationship("ModelArtifact", back_populates="versions")

    def __repr__(self) -> str:
        return f"<ModelVersion(id={self.id}, version={self.version_number})>"
