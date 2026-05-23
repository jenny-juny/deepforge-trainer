"""
DeepForge Trainer - FastAPI Application Entry Point.

Provides REST API for managing experiments, training runs,
and model exports.
"""

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.config import get_settings
from src.api.routes import router as api_router
from src.db.database import init_db

settings = get_settings()

app = FastAPI(
    title=settings.app.app_name,
    version=settings.app.app_version,
    description="Distributed model training and fine-tuning framework for industrial ML workloads",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")


@app.on_event("startup")
async def startup():
    """Initialize application resources on startup."""
    logger.info(f"Starting {settings.app.app_name} v{settings.app.app_version}")
    await init_db()
    logger.info("Database initialized")


@app.on_event("shutdown")
async def shutdown():
    """Clean up resources on shutdown."""
    logger.info("Shutting down...")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": settings.app.app_version,
        "service": settings.app.app_name,
    }


@app.get("/")
async def root():
    """Root endpoint with service information."""
    return {
        "name": settings.app.app_name,
        "version": settings.app.app_version,
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host=settings.app.host,
        port=settings.app.port,
        workers=settings.app.workers,
        reload=settings.app.debug,
    )
