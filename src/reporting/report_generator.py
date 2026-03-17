"""Consolidated monitoring report generator.

Produces JSON summary reports from monitoring results for
API consumption and dashboard rendering.

Usage
-----
    python -m src.reporting.report_generator
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger

from src.config.settings import get_settings
from src.monitoring.runner import MonitoringSummary, run_monitoring


def generate_json_report(
    summary: MonitoringSummary,
    output_dir: str | Path,
) -> Path:
    """Generate a consolidated JSON monitoring report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "overall_healthy": summary.overall_healthy,
        "total_alerts": len(summary.alerts),
        "alerts": summary.alerts,
        "months": [],
    }

    for result in summary.monthly_results:
        month_data: dict[str, Any] = {
            "month": result.month,
            "drift": {
                "total_features": result.drift_report.total_features,
                "drifted_features": result.drift_report.drifted_features,
                "drift_ratio": result.drift_report.drift_ratio,
                "severity": result.drift_report.overall_severity.value,
                "top_drifted": [
                    {
                        "feature": r.feature,
                        "statistic": r.statistic,
                        "p_value": r.p_value,
                        "severity": r.severity.value,
                    }
                    for r in sorted(
                        result.drift_report.feature_results,
                        key=lambda x: x.statistic,
                        reverse=True,
                    )[:5]
                    if r.is_drifted
                ],
            },
            "schema": {
                "is_valid": result.schema_report.is_valid,
                "n_violations": result.schema_report.n_violations,
                "n_critical": result.schema_report.n_critical,
                "n_errors": result.schema_report.n_errors,
            },
            "quality": {
                "n_rows": result.quality_report.n_rows,
                "overall_missing_rate": result.quality_report.overall_missing_rate,
                "overall_outlier_rate": result.quality_report.overall_outlier_rate,
                "has_issues": result.quality_report.has_quality_issues,
            },
            "predictions": result.prediction_stats,
        }

        # Add prediction drift if present
        if result.drift_report.prediction_drift:
            pd_result = result.drift_report.prediction_drift
            month_data["prediction_drift"] = {
                "statistic": pd_result.statistic,
                "p_value": pd_result.p_value,
                "is_drifted": pd_result.is_drifted,
                "severity": pd_result.severity.value,
            }

        # Add target drift if present
        if result.drift_report.target_drift:
            td_result = result.drift_report.target_drift
            month_data["target_drift"] = {
                "statistic": td_result.statistic,
                "p_value": td_result.p_value,
                "is_drifted": td_result.is_drifted,
                "reference_rate": td_result.reference_mean,
                "current_rate": td_result.current_mean,
            }

        report["months"].append(month_data)

    path = output_dir / "monitoring_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("Monitoring report saved: {}", path)
    return path


def main() -> None:
    """Generate monitoring report from CLI."""
    settings = get_settings()
    data_dir = settings.project_root / "data" / "raw"
    model_dir = settings.project_root / "models"
    report_dir = settings.project_root / "data" / "reports"

    summary = run_monitoring(data_dir, model_dir)
    generate_json_report(summary, report_dir)


if __name__ == "__main__":
    main()
