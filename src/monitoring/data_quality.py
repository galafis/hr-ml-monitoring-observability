"""Data quality monitoring: missingness, outliers, and summary statistics.

Tracks data quality metrics over time and detects degradation
in production data feeds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from loguru import logger


@dataclass
class MissingnessResult:
    """Missingness analysis for a single column."""

    column: str
    missing_count: int
    missing_rate: float
    exceeds_threshold: bool


@dataclass
class OutlierResult:
    """Outlier analysis for a single column."""

    column: str
    n_outliers: int
    outlier_rate: float
    lower_bound: float
    upper_bound: float


@dataclass
class DataQualityReport:
    """Complete data quality assessment."""

    period: str
    n_rows: int
    n_columns: int
    overall_missing_rate: float
    overall_outlier_rate: float
    has_quality_issues: bool
    missingness: list[MissingnessResult] = field(default_factory=list)
    outliers: list[OutlierResult] = field(default_factory=list)
    summary_stats: dict[str, dict[str, float]] = field(default_factory=dict)


class DataQualityChecker:
    """Monitor data quality for ML production systems."""

    def __init__(
        self,
        missing_threshold: float = 0.10,
        outlier_iqr_factor: float = 1.5,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.outlier_iqr_factor = outlier_iqr_factor

    def check(
        self,
        df: pd.DataFrame,
        numeric_columns: list[str],
        categorical_columns: list[str] | None = None,
        period: str = "",
    ) -> DataQualityReport:
        """Run all data quality checks."""
        missingness = self._check_missingness(df, numeric_columns)
        outliers = self._check_outliers(df, numeric_columns)
        summary = self._compute_summary(df, numeric_columns)

        total_cells = len(df) * len(numeric_columns)
        total_missing = sum(m.missing_count for m in missingness)
        total_outliers = sum(o.n_outliers for o in outliers)

        overall_missing = total_missing / max(total_cells, 1)
        overall_outlier = total_outliers / max(total_cells, 1)

        has_issues = (
            any(m.exceeds_threshold for m in missingness)
            or overall_missing > self.missing_threshold
        )

        report = DataQualityReport(
            period=period,
            n_rows=len(df),
            n_columns=len(df.columns),
            overall_missing_rate=round(overall_missing, 4),
            overall_outlier_rate=round(overall_outlier, 4),
            has_quality_issues=has_issues,
            missingness=missingness,
            outliers=outliers,
            summary_stats=summary,
        )

        logger.info(
            "Data quality [{}]: {} rows, missing={:.2%}, outliers={:.2%}, issues={}",
            period, len(df), overall_missing, overall_outlier, has_issues,
        )
        return report

    def _check_missingness(
        self,
        df: pd.DataFrame,
        columns: list[str],
    ) -> list[MissingnessResult]:
        """Analyse missing values per column."""
        results: list[MissingnessResult] = []
        for col in columns:
            if col not in df.columns:
                continue
            n_missing = int(df[col].isna().sum())
            rate = n_missing / max(len(df), 1)
            results.append(MissingnessResult(
                column=col,
                missing_count=n_missing,
                missing_rate=round(rate, 4),
                exceeds_threshold=rate > self.missing_threshold,
            ))
        return results

    def _check_outliers(
        self,
        df: pd.DataFrame,
        columns: list[str],
    ) -> list[OutlierResult]:
        """Detect outliers using IQR method."""
        results: list[OutlierResult] = []
        for col in columns:
            if col not in df.columns:
                continue
            values = df[col].dropna()
            if len(values) < 10:
                continue

            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - self.outlier_iqr_factor * iqr
            upper = q3 + self.outlier_iqr_factor * iqr

            n_outliers = int(((values < lower) | (values > upper)).sum())
            results.append(OutlierResult(
                column=col,
                n_outliers=n_outliers,
                outlier_rate=round(n_outliers / len(values), 4),
                lower_bound=round(lower, 4),
                upper_bound=round(upper, 4),
            ))
        return results

    @staticmethod
    def _compute_summary(
        df: pd.DataFrame,
        columns: list[str],
    ) -> dict[str, dict[str, float]]:
        """Compute summary statistics for numeric columns."""
        summary: dict[str, dict[str, float]] = {}
        for col in columns:
            if col not in df.columns:
                continue
            values = df[col].dropna()
            if len(values) == 0:
                continue
            summary[col] = {
                "mean": round(float(values.mean()), 4),
                "std": round(float(values.std()), 4),
                "min": round(float(values.min()), 4),
                "max": round(float(values.max()), 4),
                "median": round(float(values.median()), 4),
            }
        return summary
