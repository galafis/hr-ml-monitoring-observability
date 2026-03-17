"""Statistical drift detection for HR ML models.

Detects data drift, prediction drift, and target drift using
Kolmogorov-Smirnov tests (numeric) and chi-squared tests (categorical).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats


class DriftSeverity(str, Enum):
    """Drift severity classification."""

    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class FeatureDriftResult:
    """Drift result for a single feature."""

    feature: str
    test_name: str
    statistic: float
    p_value: float
    is_drifted: bool
    severity: DriftSeverity
    reference_mean: float | None = None
    current_mean: float | None = None
    drift_magnitude: float = 0.0


@dataclass
class DriftReport:
    """Complete drift report for one monitoring window."""

    period: str
    total_features: int
    drifted_features: int
    drift_ratio: float
    overall_severity: DriftSeverity
    feature_results: list[FeatureDriftResult] = field(default_factory=list)
    prediction_drift: FeatureDriftResult | None = None
    target_drift: FeatureDriftResult | None = None


class DriftDetector:
    """Detect data, prediction, and target drift."""

    def __init__(
        self,
        significance_level: float = 0.05,
        reference_stats: dict[str, Any] | None = None,
    ) -> None:
        self.significance_level = significance_level
        self._reference_stats = reference_stats

    def detect_data_drift(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        numeric_features: list[str],
        categorical_features: list[str],
        period: str = "",
    ) -> DriftReport:
        """Detect drift across all features."""
        results: list[FeatureDriftResult] = []

        # Numeric features: KS test
        for col in numeric_features:
            if col not in reference.columns or col not in current.columns:
                continue
            ref_vals = reference[col].dropna().values
            cur_vals = current[col].dropna().values

            if len(ref_vals) < 10 or len(cur_vals) < 10:
                continue

            ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
            is_drifted = p_value < self.significance_level
            severity = self._classify_severity(ks_stat, is_drifted)

            results.append(FeatureDriftResult(
                feature=col,
                test_name="Kolmogorov-Smirnov",
                statistic=round(float(ks_stat), 4),
                p_value=round(float(p_value), 6),
                is_drifted=is_drifted,
                severity=severity,
                reference_mean=round(float(np.mean(ref_vals)), 4),
                current_mean=round(float(np.mean(cur_vals)), 4),
                drift_magnitude=round(
                    abs(float(np.mean(cur_vals)) - float(np.mean(ref_vals)))
                    / max(float(np.std(ref_vals)), 1e-10),
                    4,
                ),
            ))

        # Categorical features: Chi-squared test
        for col in categorical_features:
            if col not in reference.columns or col not in current.columns:
                continue
            result = self._chi_squared_test(reference[col], current[col])
            if result is not None:
                results.append(result)

        drifted_count = sum(1 for r in results if r.is_drifted)
        total = len(results) if results else 1
        drift_ratio = drifted_count / total

        overall = self._overall_severity(drift_ratio, results)

        report = DriftReport(
            period=period,
            total_features=len(results),
            drifted_features=drifted_count,
            drift_ratio=round(drift_ratio, 4),
            overall_severity=overall,
            feature_results=results,
        )

        logger.info(
            "Drift report [{}]: {}/{} features drifted (severity={})",
            period, drifted_count, len(results), overall.value,
        )
        return report

    def detect_prediction_drift(
        self,
        reference_predictions: np.ndarray,
        current_predictions: np.ndarray,
    ) -> FeatureDriftResult:
        """Detect drift in model predictions (output distribution)."""
        ks_stat, p_value = stats.ks_2samp(
            reference_predictions, current_predictions,
        )
        is_drifted = p_value < self.significance_level
        severity = self._classify_severity(float(ks_stat), is_drifted)

        return FeatureDriftResult(
            feature="prediction_probability",
            test_name="Kolmogorov-Smirnov",
            statistic=round(float(ks_stat), 4),
            p_value=round(float(p_value), 6),
            is_drifted=is_drifted,
            severity=severity,
            reference_mean=round(float(np.mean(reference_predictions)), 4),
            current_mean=round(float(np.mean(current_predictions)), 4),
            drift_magnitude=round(
                abs(
                    float(np.mean(current_predictions))
                    - float(np.mean(reference_predictions))
                )
                / max(float(np.std(reference_predictions)), 1e-10),
                4,
            ),
        )

    def detect_target_drift(
        self,
        reference_target: pd.Series,
        current_target: pd.Series,
    ) -> FeatureDriftResult:
        """Detect drift in actual target distribution."""
        ref_rate = float(reference_target.mean())
        cur_rate = float(current_target.mean())

        # Proportions z-test
        n1 = len(reference_target)
        n2 = len(current_target)
        p_pool = (ref_rate * n1 + cur_rate * n2) / (n1 + n2)
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
        z_stat = (cur_rate - ref_rate) / max(se, 1e-10)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        is_drifted = p_value < self.significance_level
        severity = self._classify_severity(abs(float(z_stat)) / 3, is_drifted)

        return FeatureDriftResult(
            feature="target_turnover_rate",
            test_name="Proportions Z-test",
            statistic=round(float(z_stat), 4),
            p_value=round(float(p_value), 6),
            is_drifted=is_drifted,
            severity=severity,
            reference_mean=round(ref_rate, 4),
            current_mean=round(cur_rate, 4),
            drift_magnitude=round(abs(cur_rate - ref_rate), 4),
        )

    def _chi_squared_test(
        self,
        reference: pd.Series,
        current: pd.Series,
    ) -> FeatureDriftResult | None:
        """Chi-squared test for categorical feature drift."""
        ref_counts = reference.value_counts()
        cur_counts = current.value_counts()

        all_cats = sorted(set(ref_counts.index) | set(cur_counts.index))
        if len(all_cats) < 2:
            return None

        ref_freq = np.array([ref_counts.get(c, 0) for c in all_cats], dtype=float)
        cur_freq = np.array([cur_counts.get(c, 0) for c in all_cats], dtype=float)

        # Normalise to expected
        ref_expected = ref_freq / ref_freq.sum() * cur_freq.sum()
        ref_expected = np.maximum(ref_expected, 1e-10)

        chi2_stat, p_value = stats.chisquare(cur_freq, f_exp=ref_expected)
        is_drifted = p_value < self.significance_level
        severity = self._classify_severity(float(chi2_stat) / max(len(all_cats), 1), is_drifted)

        return FeatureDriftResult(
            feature=reference.name or "unknown",
            test_name="Chi-Squared",
            statistic=round(float(chi2_stat), 4),
            p_value=round(float(p_value), 6),
            is_drifted=is_drifted,
            severity=severity,
        )

    @staticmethod
    def _classify_severity(statistic: float, is_drifted: bool) -> DriftSeverity:
        """Classify drift severity from test statistic magnitude."""
        if not is_drifted:
            return DriftSeverity.NONE
        if statistic < 0.1:
            return DriftSeverity.LOW
        if statistic < 0.3:
            return DriftSeverity.MODERATE
        if statistic < 0.5:
            return DriftSeverity.HIGH
        return DriftSeverity.CRITICAL

    @staticmethod
    def _overall_severity(
        drift_ratio: float,
        results: list[FeatureDriftResult],
    ) -> DriftSeverity:
        """Determine overall severity from individual results."""
        if drift_ratio == 0:
            return DriftSeverity.NONE
        severities = [r.severity for r in results if r.is_drifted]
        if DriftSeverity.CRITICAL in severities:
            return DriftSeverity.CRITICAL
        if DriftSeverity.HIGH in severities or drift_ratio > 0.5:
            return DriftSeverity.HIGH
        if DriftSeverity.MODERATE in severities or drift_ratio > 0.3:
            return DriftSeverity.MODERATE
        return DriftSeverity.LOW
