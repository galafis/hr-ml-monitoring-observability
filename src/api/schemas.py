"""Pydantic v2 request/response models for the Monitoring API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str = "ok"
    model_loaded: bool = False
    data_loaded: bool = False
    uptime_seconds: float = 0.0


class DriftFeatureOut(BaseModel):
    """Drift result for a single feature."""

    feature: str
    test_name: str
    statistic: float
    p_value: float
    is_drifted: bool
    severity: str


class DriftSummaryOut(BaseModel):
    """Drift summary for one month."""

    month: int
    total_features: int
    drifted_features: int
    drift_ratio: float
    severity: str
    top_drifted: list[DriftFeatureOut] = []
    prediction_drifted: bool = False
    target_drifted: bool = False


class QualitySummaryOut(BaseModel):
    """Data quality summary for one month."""

    month: int
    n_rows: int
    overall_missing_rate: float
    overall_outlier_rate: float
    has_issues: bool


class SchemaSummaryOut(BaseModel):
    """Schema validation summary for one month."""

    month: int
    is_valid: bool
    n_violations: int
    n_critical: int
    n_errors: int


class AlertOut(BaseModel):
    """A single monitoring alert."""

    month: int
    alert_type: str = Field(alias="type")
    level: str
    message: str

    model_config = {"populate_by_name": True}


class MonitoringResponse(BaseModel):
    """Full monitoring summary response."""

    overall_healthy: bool
    total_alerts: int
    drift_summaries: list[DriftSummaryOut] = []
    quality_summaries: list[QualitySummaryOut] = []
    schema_summaries: list[SchemaSummaryOut] = []
    alerts: list[AlertOut] = []
