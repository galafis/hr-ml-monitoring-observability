"""API route definitions for the ML Monitoring service."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from src.api.schemas import (
    AlertOut,
    DriftFeatureOut,
    DriftSummaryOut,
    HealthResponse,
    MonitoringResponse,
    QualitySummaryOut,
    SchemaSummaryOut,
)
from src.monitoring.runner import MonitoringSummary

router = APIRouter(prefix="/api/v1", tags=["monitoring"])


def _get_summary(request: Request) -> MonitoringSummary:
    result: MonitoringSummary = request.app.state.monitoring_summary
    return result


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Service health check."""
    start_time: float = request.app.state.start_time
    summary = _get_summary(request)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        data_loaded=len(summary.monthly_results) > 0,
        uptime_seconds=round(time.time() - start_time, 1),
    )


@router.get("/monitoring/latest", response_model=MonitoringResponse)
async def monitoring_latest(request: Request) -> MonitoringResponse:
    """Get latest monitoring results."""
    summary = _get_summary(request)

    drift_summaries: list[DriftSummaryOut] = []
    quality_summaries: list[QualitySummaryOut] = []
    schema_summaries: list[SchemaSummaryOut] = []

    for result in summary.monthly_results:
        dr = result.drift_report
        top_drifted = [
            DriftFeatureOut(
                feature=r.feature,
                test_name=r.test_name,
                statistic=r.statistic,
                p_value=r.p_value,
                is_drifted=r.is_drifted,
                severity=r.severity.value,
            )
            for r in sorted(
                dr.feature_results,
                key=lambda x: x.statistic,
                reverse=True,
            )[:5]
            if r.is_drifted
        ]

        drift_summaries.append(DriftSummaryOut(
            month=result.month,
            total_features=dr.total_features,
            drifted_features=dr.drifted_features,
            drift_ratio=dr.drift_ratio,
            severity=dr.overall_severity.value,
            top_drifted=top_drifted,
            prediction_drifted=(
                dr.prediction_drift.is_drifted if dr.prediction_drift else False
            ),
            target_drifted=(
                dr.target_drift.is_drifted if dr.target_drift else False
            ),
        ))

        quality_summaries.append(QualitySummaryOut(
            month=result.month,
            n_rows=result.quality_report.n_rows,
            overall_missing_rate=result.quality_report.overall_missing_rate,
            overall_outlier_rate=result.quality_report.overall_outlier_rate,
            has_issues=result.quality_report.has_quality_issues,
        ))

        schema_summaries.append(SchemaSummaryOut(
            month=result.month,
            is_valid=result.schema_report.is_valid,
            n_violations=result.schema_report.n_violations,
            n_critical=result.schema_report.n_critical,
            n_errors=result.schema_report.n_errors,
        ))

    alerts_out = [
        AlertOut(
            month=a["month"],
            type=a["type"],
            level=a["level"],
            message=a["message"],
        )
        for a in summary.alerts
    ]

    return MonitoringResponse(
        overall_healthy=summary.overall_healthy,
        total_alerts=len(summary.alerts),
        drift_summaries=drift_summaries,
        quality_summaries=quality_summaries,
        schema_summaries=schema_summaries,
        alerts=alerts_out,
    )
