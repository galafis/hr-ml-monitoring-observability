"""Tests for the alert engine."""

from __future__ import annotations

import pytest

from src.monitoring.drift_detector import (
    DriftReport,
    DriftSeverity,
    FeatureDriftResult,
)
from src.monitoring.schema_validator import (
    SchemaReport,
    SchemaViolation,
    ValidationSeverity,
)
from src.reporting.alert_engine import AlertEngine, AlertLevel


class TestAlertEngine:
    """Tests for AlertEngine."""

    @pytest.fixture()
    def engine(self) -> AlertEngine:
        return AlertEngine(
            drift_warn_ratio=0.2,
            drift_critical_ratio=0.5,
        )

    def test_no_alerts_for_clean_drift(
        self, engine: AlertEngine,
    ) -> None:
        report = DriftReport(
            period="clean",
            total_features=10,
            drifted_features=0,
            drift_ratio=0.0,
            overall_severity=DriftSeverity.NONE,
        )
        alerts = engine.evaluate_drift(report)
        assert len(alerts) == 0

    def test_warning_for_moderate_drift(
        self, engine: AlertEngine,
    ) -> None:
        report = DriftReport(
            period="moderate",
            total_features=10,
            drifted_features=3,
            drift_ratio=0.3,
            overall_severity=DriftSeverity.MODERATE,
        )
        alerts = engine.evaluate_drift(report)
        assert len(alerts) == 1
        assert alerts[0].level == AlertLevel.WARNING

    def test_critical_for_severe_drift(
        self, engine: AlertEngine,
    ) -> None:
        report = DriftReport(
            period="severe",
            total_features=10,
            drifted_features=7,
            drift_ratio=0.7,
            overall_severity=DriftSeverity.CRITICAL,
        )
        alerts = engine.evaluate_drift(report)
        assert any(a.level == AlertLevel.CRITICAL for a in alerts)

    def test_prediction_drift_alert(
        self, engine: AlertEngine,
    ) -> None:
        pred_drift = FeatureDriftResult(
            feature="prediction",
            test_name="KS",
            statistic=0.5,
            p_value=0.001,
            is_drifted=True,
            severity=DriftSeverity.HIGH,
        )
        report = DriftReport(
            period="pred_drift",
            total_features=10,
            drifted_features=1,
            drift_ratio=0.1,
            overall_severity=DriftSeverity.LOW,
            prediction_drift=pred_drift,
        )
        alerts = engine.evaluate_drift(report)
        pred_alerts = [a for a in alerts if "Prediction" in a.title]
        assert len(pred_alerts) == 1

    def test_schema_alert_on_invalid(
        self, engine: AlertEngine,
    ) -> None:
        report = SchemaReport(
            is_valid=False,
            n_violations=3,
            n_warnings=1,
            n_errors=1,
            n_critical=1,
            violations=[
                SchemaViolation(
                    column="dept",
                    check_type="missing",
                    expected="present",
                    actual="missing",
                    severity=ValidationSeverity.CRITICAL,
                ),
            ],
        )
        alerts = engine.evaluate_schema(report)
        assert len(alerts) == 1
        assert alerts[0].level == AlertLevel.CRITICAL

    def test_no_schema_alert_on_valid(
        self, engine: AlertEngine,
    ) -> None:
        report = SchemaReport(
            is_valid=True,
            n_violations=0,
            n_warnings=0,
            n_errors=0,
            n_critical=0,
        )
        alerts = engine.evaluate_schema(report)
        assert len(alerts) == 0

    def test_history_tracking(
        self, engine: AlertEngine,
    ) -> None:
        report = DriftReport(
            period="test",
            total_features=10,
            drifted_features=6,
            drift_ratio=0.6,
            overall_severity=DriftSeverity.HIGH,
        )
        engine.evaluate_drift(report)
        assert len(engine.history) > 0
        engine.clear_history()
        assert len(engine.history) == 0
