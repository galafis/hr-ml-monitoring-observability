"""Tests for the data quality checker."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.model_trainer import NUMERIC_FEATURES
from src.monitoring.data_quality import (
    DataQualityChecker,
    DataQualityReport,
)


class TestDataQualityChecker:
    """Tests for DataQualityChecker."""

    @pytest.fixture()
    def checker(self) -> DataQualityChecker:
        return DataQualityChecker(missing_threshold=0.10)

    def test_clean_data_no_issues(
        self,
        checker: DataQualityChecker,
        training_df: pd.DataFrame,
    ) -> None:
        report = checker.check(training_df, NUMERIC_FEATURES, period="clean")
        assert isinstance(report, DataQualityReport)
        assert report.overall_missing_rate == 0.0
        assert report.has_quality_issues is False

    def test_data_with_missing_detected(
        self,
        checker: DataQualityChecker,
        production_month_2: pd.DataFrame,
    ) -> None:
        report = checker.check(
            production_month_2, NUMERIC_FEATURES, period="month_2",
        )
        assert report.overall_missing_rate > 0

    def test_missingness_details(
        self,
        checker: DataQualityChecker,
        production_month_2: pd.DataFrame,
    ) -> None:
        report = checker.check(
            production_month_2, NUMERIC_FEATURES, period="month_2",
        )
        assert len(report.missingness) > 0
        assert any(m.missing_count > 0 for m in report.missingness)

    def test_outlier_detection(
        self, checker: DataQualityChecker,
    ) -> None:
        df = pd.DataFrame({
            "age": [30, 31, 32, 33, 100, 29, 28, 35, 34, 36, 31, 30],
        })
        report = checker.check(df, ["age"], period="outlier_test")
        age_outliers = [o for o in report.outliers if o.column == "age"]
        assert len(age_outliers) > 0
        assert age_outliers[0].n_outliers > 0

    def test_summary_stats(
        self,
        checker: DataQualityChecker,
        training_df: pd.DataFrame,
    ) -> None:
        report = checker.check(training_df, NUMERIC_FEATURES)
        assert "age" in report.summary_stats
        assert "mean" in report.summary_stats["age"]

    def test_report_row_count(
        self,
        checker: DataQualityChecker,
        training_df: pd.DataFrame,
    ) -> None:
        report = checker.check(training_df, NUMERIC_FEATURES)
        assert report.n_rows == len(training_df)
