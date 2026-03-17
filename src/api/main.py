"""FastAPI application factory for the ML Monitoring service."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from loguru import logger

from src.api.routes import router
from src.config.settings import get_settings
from src.data.generator import HRDataGenerator
from src.data.model_trainer import TurnoverModelTrainer
from src.monitoring.runner import run_monitoring


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Generate data, train model, and run monitoring on startup."""
    settings = get_settings()
    data_dir = settings.project_root / "data" / "raw"
    model_dir = settings.project_root / "models"

    # Generate data if missing
    if not (data_dir / "training_data.csv").exists():
        logger.info("Generating synthetic datasets...")
        gen = HRDataGenerator(
            n_employees=settings.data.num_employees,
            seed=settings.data.seed,
        )
        gen.save_all(data_dir)

    # Train model if missing
    if not (model_dir / "turnover_model.joblib").exists():
        logger.info("Training baseline model...")
        train_df = pd.read_csv(data_dir / "training_data.csv")
        trainer = TurnoverModelTrainer()
        trainer.train(train_df)
        trainer.save(model_dir)

    # Run monitoring
    logger.info("Running monitoring pipeline...")
    summary = run_monitoring(data_dir, model_dir)

    app.state.start_time = time.time()
    app.state.monitoring_summary = summary

    logger.info("Monitoring service ready")
    yield
    logger.info("Shutting down monitoring service")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="HR ML Monitoring & Observability",
        description=(
            "Production monitoring for HR turnover prediction models: "
            "drift detection, schema validation, data quality, and alerting"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
