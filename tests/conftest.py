"""Shared test fixtures for HR ML monitoring tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generator import HRDataGenerator
from src.data.model_trainer import TurnoverModelTrainer


@pytest.fixture(scope="session")
def generator() -> HRDataGenerator:
    """Small data generator for testing."""
    return HRDataGenerator(n_employees=200, seed=99)


@pytest.fixture(scope="session")
def training_df(generator: HRDataGenerator) -> pd.DataFrame:
    return generator.generate_training_data()


@pytest.fixture(scope="session")
def production_month_1(generator: HRDataGenerator) -> pd.DataFrame:
    return generator.generate_production_month(1, n=50)


@pytest.fixture(scope="session")
def production_month_2(generator: HRDataGenerator) -> pd.DataFrame:
    return generator.generate_production_month(2, n=50)


@pytest.fixture(scope="session")
def production_month_3(generator: HRDataGenerator) -> pd.DataFrame:
    return generator.generate_production_month(3, n=50)


@pytest.fixture(scope="session")
def trainer(training_df: pd.DataFrame) -> TurnoverModelTrainer:
    """Trained model for testing."""
    t = TurnoverModelTrainer(random_state=99)
    t.train(training_df)
    return t
