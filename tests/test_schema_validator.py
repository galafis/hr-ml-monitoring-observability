"""Tests for the schema validator."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generator import DEPARTMENTS, EDUCATION_LEVELS, FEATURE_SCHEMA, GENDERS
from src.monitoring.schema_validator import (
    SchemaReport,
    SchemaValidator,
)


class TestSchemaValidator:
    """Tests for SchemaValidator."""

    @pytest.fixture()
    def validator(self) -> SchemaValidator:
        return SchemaValidator(
            expected_columns=list(FEATURE_SCHEMA.keys()),
            expected_dtypes=FEATURE_SCHEMA,
            allowed_values={
                "department": DEPARTMENTS,
                "gender": GENDERS,
                "education_level": EDUCATION_LEVELS,
            },
            numeric_ranges={
                "age": (18, 70),
                "monthly_salary": (0, 100000),
                "satisfaction_score": (1.0, 5.0),
            },
            strict=True,
        )

    def test_valid_data_passes(
        self,
        validator: SchemaValidator,
        training_df: pd.DataFrame,
    ) -> None:
        report = validator.validate(training_df)
        assert isinstance(report, SchemaReport)
        assert report.is_valid is True

    def test_missing_column_detected(
        self, validator: SchemaValidator,
    ) -> None:
        df = pd.DataFrame({"employee_id": [1], "age": [30]})
        report = validator.validate(df)
        assert report.is_valid is False
        assert report.n_critical > 0

    def test_unexpected_category_detected(
        self, validator: SchemaValidator,
    ) -> None:
        df = pd.DataFrame({
            col: [0] for col in FEATURE_SCHEMA
        })
        df["department"] = "Unknown_Dept"
        report = validator.validate(df)
        unexpected = [
            v for v in report.violations if v.check_type == "unexpected_values"
        ]
        assert len(unexpected) > 0

    def test_negative_salary_detected(
        self, validator: SchemaValidator,
    ) -> None:
        df = pd.DataFrame({col: [0] for col in FEATURE_SCHEMA})
        df["monthly_salary"] = [-100.0]
        df["department"] = "Engineering"
        df["gender"] = "M"
        df["education_level"] = "Bachelor"
        report = validator.validate(df)
        below_range = [
            v for v in report.violations if v.check_type == "below_range"
        ]
        assert len(below_range) > 0

    def test_month_3_has_violations(
        self,
        validator: SchemaValidator,
        production_month_3: pd.DataFrame,
    ) -> None:
        report = validator.validate(production_month_3)
        assert report.n_violations > 0

    def test_month_1_mostly_valid(
        self,
        validator: SchemaValidator,
        production_month_1: pd.DataFrame,
    ) -> None:
        report = validator.validate(production_month_1)
        assert report.n_critical == 0
