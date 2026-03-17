"""Alert engine for ML monitoring.

Evaluates monitoring results and dispatches alerts via
configurable channels (log, email stub, Slack stub).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger

from src.monitoring.drift_detector import DriftReport, DriftSeverity
from src.monitoring.schema_validator import SchemaReport


class AlertLevel(str, Enum):
    """Alert severity level."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    """A single monitoring alert."""

    timestamp: str
    level: AlertLevel
    source: str
    title: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    acknowledged: bool = False


class AlertEngine:
    """Evaluate monitoring results and generate alerts."""

    def __init__(
        self,
        drift_warn_ratio: float = 0.2,
        drift_critical_ratio: float = 0.5,
        log_only: bool = True,
    ) -> None:
        self.drift_warn_ratio = drift_warn_ratio
        self.drift_critical_ratio = drift_critical_ratio
        self.log_only = log_only
        self._history: list[Alert] = []

    def evaluate_drift(self, report: DriftReport) -> list[Alert]:
        """Generate alerts from a drift report."""
        alerts: list[Alert] = []
        ts = dt.datetime.now(tz=dt.timezone.utc).isoformat()

        if report.drift_ratio >= self.drift_critical_ratio:
            alerts.append(Alert(
                timestamp=ts,
                level=AlertLevel.CRITICAL,
                source="drift_detector",
                title="Severe Data Drift Detected",
                message=(
                    f"Period {report.period}: {report.drifted_features}/"
                    f"{report.total_features} features drifted "
                    f"({report.drift_ratio:.0%}). "
                    f"Severity: {report.overall_severity.value}."
                ),
                details={
                    "period": report.period,
                    "drift_ratio": report.drift_ratio,
                    "severity": report.overall_severity.value,
                    "drifted_features": [
                        r.feature for r in report.feature_results if r.is_drifted
                    ],
                },
            ))
        elif report.drift_ratio >= self.drift_warn_ratio:
            alerts.append(Alert(
                timestamp=ts,
                level=AlertLevel.WARNING,
                source="drift_detector",
                title="Moderate Data Drift Detected",
                message=(
                    f"Period {report.period}: {report.drifted_features}/"
                    f"{report.total_features} features drifted "
                    f"({report.drift_ratio:.0%})."
                ),
                details={
                    "period": report.period,
                    "drift_ratio": report.drift_ratio,
                },
            ))

        # Prediction drift
        if report.prediction_drift and report.prediction_drift.is_drifted:
            level = (
                AlertLevel.CRITICAL
                if report.prediction_drift.severity
                in (DriftSeverity.HIGH, DriftSeverity.CRITICAL)
                else AlertLevel.WARNING
            )
            alerts.append(Alert(
                timestamp=ts,
                level=level,
                source="drift_detector",
                title="Prediction Distribution Drift",
                message=(
                    f"Model output distribution has shifted "
                    f"(KS={report.prediction_drift.statistic:.4f}, "
                    f"p={report.prediction_drift.p_value:.4f})."
                ),
                details={"prediction_drift": report.prediction_drift.statistic},
            ))

        self._dispatch(alerts)
        return alerts

    def evaluate_schema(self, report: SchemaReport) -> list[Alert]:
        """Generate alerts from a schema validation report."""
        alerts: list[Alert] = []
        ts = dt.datetime.now(tz=dt.timezone.utc).isoformat()

        if not report.is_valid:
            alerts.append(Alert(
                timestamp=ts,
                level=AlertLevel.CRITICAL,
                source="schema_validator",
                title="Schema Validation Failed",
                message=(
                    f"Schema invalid: {report.n_critical} critical, "
                    f"{report.n_errors} errors, {report.n_warnings} warnings."
                ),
                details={
                    "violations": [
                        {
                            "column": v.column,
                            "type": v.check_type,
                            "severity": v.severity.value,
                        }
                        for v in report.violations
                    ],
                },
            ))

        self._dispatch(alerts)
        return alerts

    def _dispatch(self, alerts: list[Alert]) -> None:
        """Dispatch alerts to configured channels."""
        for alert in alerts:
            self._history.append(alert)
            if alert.level == AlertLevel.CRITICAL:
                logger.error("[ALERT] {}: {}", alert.title, alert.message)
            elif alert.level == AlertLevel.WARNING:
                logger.warning("[ALERT] {}: {}", alert.title, alert.message)
            else:
                logger.info("[ALERT] {}: {}", alert.title, alert.message)

    @property
    def history(self) -> list[Alert]:
        """Return alert history."""
        return list(self._history)

    def clear_history(self) -> None:
        """Clear alert history."""
        self._history.clear()
