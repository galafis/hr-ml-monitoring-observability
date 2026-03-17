"""Tests for the drift detector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.model_trainer import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.monitoring.drift_detector import (
    DriftDetector,
    DriftReport,
    DriftSeverity,
    FeatureDriftResult,
)


class TestDriftDetector:
    """Tests for DriftDetector."""

    @pytest.fixture()
    def detector(self) -> DriftDetector:
        return DriftDetector(significance_level=0.05)

    def test_no_drift_same_data(
        self,
        detector: DriftDetector,
        training_df: pd.DataFrame,
    ) -> None:
        report = detector.detect_data_drift(
            reference=training_df,
            current=training_df.sample(50, random_state=42),
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
            period="test_no_drift",
        )
        assert isinstance(report, DriftReport)
        # Sampling from same distribution should have low drift
        assert report.drift_ratio < 0.5

    def test_drift_detected_month_3(
        self,
        detector: DriftDetector,
        training_df: pd.DataFrame,
        production_month_3: pd.DataFrame,
    ) -> None:
        report = detector.detect_data_drift(
            reference=training_df,
            current=production_month_3,
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
            period="month_3",
        )
        # Month 3 has severe drift
        assert report.drifted_features > 0

    def test_report_has_feature_results(
        self,
        detector: DriftDetector,
        training_df: pd.DataFrame,
        production_month_1: pd.DataFrame,
    ) -> None:
        report = detector.detect_data_drift(
            reference=training_df,
            current=production_month_1,
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
        )
        assert len(report.feature_results) > 0
        assert all(
            isinstance(r, FeatureDriftResult) for r in report.feature_results
        )

    def test_prediction_drift(self, detector: DriftDetector) -> None:
        rng = np.random.default_rng(42)
        ref_preds = rng.normal(0.3, 0.1, 200)
        cur_preds = rng.normal(0.6, 0.15, 100)  # shifted
        result = detector.detect_prediction_drift(ref_preds, cur_preds)
        assert bool(result.is_drifted) is True
        assert result.severity != DriftSeverity.NONE

    def test_target_drift(self, detector: DriftDetector) -> None:
        ref_target = pd.Series([0] * 80 + [1] * 20)  # 20% turnover
        cur_target = pd.Series([0] * 50 + [1] * 50)  # 50% turnover
        result = detector.detect_target_drift(ref_target, cur_target)
        assert bool(result.is_drifted) is True

    def test_no_target_drift(self, detector: DriftDetector) -> None:
        ref_target = pd.Series([0] * 80 + [1] * 20)
        cur_target = pd.Series([0] * 82 + [1] * 18)
        result = detector.detect_target_drift(ref_target, cur_target)
        assert bool(result.is_drifted) is False

    def test_severity_classification(self) -> None:
        assert DriftDetector._classify_severity(0.01, True) == DriftSeverity.LOW
        assert DriftDetector._classify_severity(0.2, True) == DriftSeverity.MODERATE
        assert DriftDetector._classify_severity(0.4, True) == DriftSeverity.HIGH
        assert DriftDetector._classify_severity(0.6, True) == DriftSeverity.CRITICAL
        assert DriftDetector._classify_severity(0.9, False) == DriftSeverity.NONE
