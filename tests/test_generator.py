"""Tests for the HR data generator."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from src.data.generator import (
    DEPARTMENTS,
    EDUCATION_LEVELS,
    GENDERS,
    HRDataGenerator,
)


class TestHRDataGenerator:
    """Tests for HRDataGenerator."""

    def test_training_data_shape(self, training_df: pd.DataFrame) -> None:
        assert len(training_df) == 200
        assert "employee_id" in training_df.columns
        assert "left" in training_df.columns

    def test_training_columns(self, training_df: pd.DataFrame) -> None:
        expected = {
            "employee_id", "age", "gender", "department", "education_level",
            "tenure_years", "monthly_salary", "satisfaction_score",
            "performance_rating", "overtime_hours_monthly",
            "distance_from_home_km", "num_projects", "last_promotion_years",
            "training_hours_yearly", "work_life_balance", "manager_rating",
            "left",
        }
        assert expected.issubset(set(training_df.columns))

    def test_departments_valid(self, training_df: pd.DataFrame) -> None:
        for dept in training_df["department"].unique():
            assert dept in DEPARTMENTS

    def test_genders_valid(self, training_df: pd.DataFrame) -> None:
        for g in training_df["gender"].unique():
            assert g in GENDERS

    def test_education_valid(self, training_df: pd.DataFrame) -> None:
        for e in training_df["education_level"].unique():
            assert e in EDUCATION_LEVELS

    def test_target_binary(self, training_df: pd.DataFrame) -> None:
        assert set(training_df["left"].unique()).issubset({0, 1})

    def test_no_missing_in_training(self, training_df: pd.DataFrame) -> None:
        assert training_df.isna().sum().sum() == 0

    def test_production_month_1_no_drift(
        self, production_month_1: pd.DataFrame,
    ) -> None:
        assert len(production_month_1) == 50
        # Month 1 should have no missing or schema errors
        assert production_month_1.isna().sum().sum() == 0

    def test_production_month_2_has_missing(
        self, production_month_2: pd.DataFrame,
    ) -> None:
        assert production_month_2.isna().sum().sum() > 0

    def test_production_month_3_has_schema_errors(
        self, production_month_3: pd.DataFrame,
    ) -> None:
        # Month 3 should have unexpected departments
        depts = set(production_month_3["department"].unique())
        assert "Unknown_Dept" in depts

    def test_save_all(self) -> None:
        gen = HRDataGenerator(n_employees=50, seed=123)
        with tempfile.TemporaryDirectory() as tmp:
            paths = gen.save_all(tmp)
            assert len(paths) == 4
            for p in paths.values():
                assert Path(p).exists()

    def test_reproducibility(self) -> None:
        gen1 = HRDataGenerator(n_employees=50, seed=77)
        gen2 = HRDataGenerator(n_employees=50, seed=77)
        d1 = gen1.generate_training_data()
        d2 = gen2.generate_training_data()
        pd.testing.assert_frame_equal(d1, d2)

    def test_salary_positive_in_training(
        self, training_df: pd.DataFrame,
    ) -> None:
        assert (training_df["monthly_salary"] > 0).all()

    def test_age_range(self, training_df: pd.DataFrame) -> None:
        assert training_df["age"].min() >= 22
        assert training_df["age"].max() <= 62
