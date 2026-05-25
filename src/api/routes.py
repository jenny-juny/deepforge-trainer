"""
API Routes - REST endpoints for experiment management and training control.
"""

from datetime import datetime
from typing import List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.database import get_db
from src.models.experiment import Experiment, ExperimentStatus
from src.models.training_run import TrainingRun, TrainingRunStatus
from src.models.model_registry import ModelArtifact
from src.api.schemas import (
    ExperimentCreate, ExperimentUpdate, ExperimentResponse,
    TrainingRunCreate, TrainingRunUpdate, TrainingRunResponse,
    ModelArtifactCreate, ModelArtifactResponse,
    ExportRequest, ExportResponse,
)

router = APIRouter()


# ---- Experiments ----

@router.post("/experiments", response_model=ExperimentResponse, status_code=201)
async def create_experiment(data: ExperimentCreate, db: AsyncSession = Depends(get_db)):
    experiment = Experiment(
        id=str(uuid4()),
        name=data.name,
        description=data.description,
        project=data.project,
        config=data.config,
        hyperparameters=data.hyperparameters,
        tags=data.tags,
    )
    db.add(experiment)
    await db.flush()
    return experiment


@router.get("/experiments", response_model=List[ExperimentResponse])
async def list_experiments(
    project: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    query = select(Experiment)
    if project:
        query = query.where(Experiment.project == project)
    if status:
        query = query.where(Experiment.status == status)
    query = query.order_by(Experiment.created_at.desc()).offset(offset).limit(limit)
    result = await db.execute(query)
    return result.scalars().all()


@router.get("/experiments/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(experiment_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Experiment).where(Experiment.id == experiment_id))
    experiment = result.scalar_one_or_none()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return experiment


@router.patch("/experiments/{experiment_id}", response_model=ExperimentResponse)
async def update_experiment(
    experiment_id: str,
    data: ExperimentUpdate,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Experiment).where(Experiment.id == experiment_id))
    experiment = result.scalar_one_or_none()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(experiment, key, value)
    await db.flush()
    return experiment


@router.delete("/experiments/{experiment_id}", status_code=204)
async def delete_experiment(experiment_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Experiment).where(Experiment.id == experiment_id))
    experiment = result.scalar_one_or_none()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    await db.delete(experiment)
    return None


# ---- Training Runs ----

@router.post("/training-runs", response_model=TrainingRunResponse, status_code=201)
async def create_training_run(data: TrainingRunCreate, db: AsyncSession = Depends(get_db)):
    # Verify experiment exists
    exp_result = await db.execute(select(Experiment).where(Experiment.id == data.experiment_id))
    if not exp_result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Experiment not found")

    run = TrainingRun(
        id=str(uuid4()),
        experiment_id=data.experiment_id,
        run_name=data.run_name,
        config=data.config,
        hyperparameters=data.hyperparameters,
        total_epochs=data.total_epochs,
        total_steps=data.total_steps,
        num_gpus=data.num_gpus,
        gpu_type=data.gpu_type,
        mixed_precision=data.mixed_precision,
        backend=data.backend,
    )
    db.add(run)
    await db.flush()
    return run


@router.get("/training-runs", response_model=List[TrainingRunResponse])
async def list_training_runs(
    experiment_id: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    query = select(TrainingRun)
    if experiment_id:
        query = query.where(TrainingRun.experiment_id == experiment_id)
    if status:
        query = query.where(TrainingRun.status == status)
    query = query.order_by(TrainingRun.created_at.desc()).offset(offset).limit(limit)
    result = await db.execute(query)
    return result.scalars().all()


@router.get("/training-runs/{run_id}", response_model=TrainingRunResponse)
async def get_training_run(run_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(TrainingRun).where(TrainingRun.id == run_id))
    run = result.scalar_one_or_none()
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    return run


@router.patch("/training-runs/{run_id}", response_model=TrainingRunResponse)
async def update_training_run(
    run_id: str,
    data: TrainingRunUpdate,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(TrainingRun).where(TrainingRun.id == run_id))
    run = result.scalar_one_or_none()
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(run, key, value)
    await db.flush()
    return run


# ---- Model Artifacts ----

@router.post("/models", response_model=ModelArtifactResponse, status_code=201)
async def register_model(data: ModelArtifactCreate, db: AsyncSession = Depends(get_db)):
    model = ModelArtifact(
        id=str(uuid4()),
        name=data.name,
        description=data.description,
        storage_path=data.storage_path,
        storage_type=data.storage_type,
        format=data.format,
        framework=data.framework,
        precision=data.precision,
        experiment_id=data.experiment_id,
        tags=data.tags,
        metadata_json=data.metadata_json,
    )
    db.add(model)
    await db.flush()
    return model


@router.get("/models", response_model=List[ModelArtifactResponse])
async def list_models(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    query = select(ModelArtifact).order_by(
        ModelArtifact.created_at.desc()
    ).offset(offset).limit(limit)
    result = await db.execute(query)
    return result.scalars().all()


# ---- Health / Stats ----

@router.get("/stats")
async def get_stats(db: AsyncSession = Depends(get_db)):
    exp_count = await db.execute(select(func.count(Experiment.id)))
    run_count = await db.execute(select(func.count(TrainingRun.id)))
    model_count = await db.execute(select(func.count(ModelArtifact.id)))
    return {
        "experiments": exp_count.scalar(),
        "training_runs": run_count.scalar(),
        "models": model_count.scalar(),
    }
