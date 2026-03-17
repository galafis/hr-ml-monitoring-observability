"""Monitoring orchestration runner.

Runs all monitoring checks (drift, schema, data quality) for each
production month and produces a consolidated monitoring summary.

Usage
-----
    python -m src.monitoring.runner
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.config.settings import get_settings
from src.data.generator import (
    DEPARTMENTS,
    EDUCATION_LEVELS,
    FEATURE_SCHEMA,
    GENDERS,
)
from src.data.model_trainer import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    TurnoverModelTrainer,
)
from src.monitoring.data_quality import DataQualityChecker, DataQualityReport
from src.monitoring.drift_detector import DriftDetector, DriftReport
from src.monitoring.schema_validator import SchemaReport, SchemaValidator


@dataclass
class MonthlyMonitoringResult:
    """All monitoring results for a single production month."""

    month: int
    drift_report: DriftReport
    schema_report: SchemaReport
    quality_report: DataQualityReport
    prediction_stats: dict[str, float] = field(default_factory=dict)


@dataclass
class MonitoringSummary:
    """Full monitoring summary across all production months."""

    monthly_results: list[MonthlyMonitoringResult] = field(default_factory=list)
    overall_healthy: bool = True
    alerts: list[dict[str, Any]] = field(default_factory=list)


def run_monitoring(
    data_dir: str | Path,
    model_dir: str | Path,
) -> MonitoringSummary:
    """Run full monitoring pipeline."""
    data_dir = Path(data_dir)
    model_dir = Path(model_dir)
    settings = get_settings()

    # Load training data and model
    train_df = pd.read_csv(data_dir / "training_data.csv")
    trainer = TurnoverModelTrainer.load(model_dir)

    # Reference predictions
    ref_predictions = trainer.predict(train_df)

    # Initialise monitors
    drift_detector = DriftDetector(
        significance_level=settings.monitor.drift_threshold,
    )

    expected_cols = list(FEATURE_SCHEMA.keys())
    schema_validator = SchemaValidator(
        expected_columns=expected_cols,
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
            "performance_rating": (1.0, 5.0),
            "work_life_balance": (1, 4),
            "manager_rating": (1.0, 5.0),
        },
        strict=settings.monitor.schema_strict,
    )

    quality_checker = DataQualityChecker(
        missing_threshold=settings.monitor.missing_threshold,
    )

    summary = MonitoringSummary()

    for month in range(1, 4):
        prod_path = data_dir / f"production_month_{month}.csv"
        if not prod_path.exists():
            logger.warning("Production data not found: {}", prod_path)
            continue

        prod_df = pd.read_csv(prod_path)
        logger.info("Monitoring month {}: {} rows", month, len(prod_df))

        # Drift detection
        drift_report = drift_detector.detect_data_drift(
            reference=train_df,
            current=prod_df,
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
            period=f"month_{month}",
        )

        # Prediction drift
        prod_predictions = trainer.predict(prod_df)
        pred_drift = drift_detector.detect_prediction_drift(
            ref_predictions, prod_predictions,
        )
        drift_report.prediction_drift = pred_drift

        # Target drift (if target available)
        if TARGET in prod_df.columns:
            target_drift = drift_detector.detect_target_drift(
                train_df[TARGET], prod_df[TARGET],
            )
            drift_report.target_drift = target_drift

        # Schema validation
        schema_report = schema_validator.validate(prod_df)

        # Data quality
        quality_report = quality_checker.check(
            prod_df,
            numeric_columns=NUMERIC_FEATURES,
            period=f"month_{month}",
        )

        # Prediction stats
        pred_stats = {
            "mean_prediction": round(float(np.mean(prod_predictions)), 4),
            "std_prediction": round(float(np.std(prod_predictions)), 4),
            "positive_rate": round(float((prod_predictions > 0.5).mean()), 4),
        }

        result = MonthlyMonitoringResult(
            month=month,
            drift_report=drift_report,
            schema_report=schema_report,
            quality_report=quality_report,
            prediction_stats=pred_stats,
        )
        summary.monthly_results.append(result)

        # Generate alerts
        alerts = _generate_alerts(result)
        summary.alerts.extend(alerts)

    summary.overall_healthy = len(summary.alerts) == 0 or all(
        a["level"] == "info" for a in summary.alerts
    )

    logger.info(
        "Monitoring complete: {} months, {} alerts, healthy={}",
        len(summary.monthly_results), len(summary.alerts), summary.overall_healthy,
    )
    return summary


def _generate_alerts(result: MonthlyMonitoringResult) -> list[dict[str, Any]]:
    """Generate alerts from monitoring results."""
    alerts: list[dict[str, Any]] = []

    # Drift alerts
    dr = result.drift_report
    if dr.drift_ratio > 0.5:
        alerts.append({
            "month": result.month,
            "type": "data_drift",
            "level": "critical",
            "message": (
                f"Severe data drift detected: {dr.drifted_features}/{dr.total_features} "
                f"features drifted ({dr.drift_ratio:.0%})"
            ),
        })
    elif dr.drift_ratio > 0.2:
        alerts.append({
            "month": result.month,
            "type": "data_drift",
            "level": "warning",
            "message": (
                f"Moderate data drift: {dr.drifted_features}/{dr.total_features} "
                f"features drifted ({dr.drift_ratio:.0%})"
            ),
        })

    # Prediction drift
    if dr.prediction_drift and dr.prediction_drift.is_drifted:
        alerts.append({
            "month": result.month,
            "type": "prediction_drift",
            "level": "critical",
            "message": (
                f"Prediction distribution shifted "
                f"(p={dr.prediction_drift.p_value:.4f})"
            ),
        })

    # Schema alerts
    sr = result.schema_report
    if not sr.is_valid:
        alerts.append({
            "month": result.month,
            "type": "schema_violation",
            "level": "critical",
            "message": f"Schema invalid: {sr.n_critical} critical, {sr.n_errors} errors",
        })

    # Quality alerts
    qr = result.quality_report
    if qr.has_quality_issues:
        alerts.append({
            "month": result.month,
            "type": "data_quality",
            "level": "warning",
            "message": f"Data quality issues: missing rate={qr.overall_missing_rate:.2%}",
        })

    return alerts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Run monitoring from CLI."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run ML monitoring pipeline")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(settings.project_root / "data" / "raw"),
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(settings.project_root / "models"),
    )
    args = parser.parse_args(argv)

    summary = run_monitoring(args.data_dir, args.model_dir)

    for alert in summary.alerts:
        level = alert["level"]
        if level == "critical":
            logger.error("[ALERT] Month {}: {}", alert["month"], alert["message"])
        elif level == "warning":
            logger.warning("[ALERT] Month {}: {}", alert["month"], alert["message"])
        else:
            logger.info("[ALERT] Month {}: {}", alert["month"], alert["message"])


if __name__ == "__main__":
    main(sys.argv[1:])
