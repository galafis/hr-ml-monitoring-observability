"""Centralised application settings using Pydantic v2 BaseSettings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class DataSettings(BaseSettings):
    """Data generation configuration."""

    model_config = SettingsConfigDict(env_prefix="DATA_")

    seed: int = Field(default=42, alias="DATA_SEED")
    num_employees: int = Field(default=2000, alias="DATA_NUM_EMPLOYEES")
    training_months: int = Field(default=12, alias="DATA_TRAINING_MONTHS")
    production_months: int = Field(default=3, alias="DATA_PRODUCTION_MONTHS")


class ModelSettings(BaseSettings):
    """Model configuration."""

    model_config = SettingsConfigDict(env_prefix="MODEL_")

    model_type: str = Field(default="random_forest", alias="MODEL_TYPE")
    threshold: float = Field(default=0.5, alias="MODEL_THRESHOLD")


class MonitorSettings(BaseSettings):
    """Monitoring thresholds."""

    model_config = SettingsConfigDict(env_prefix="MONITOR_")

    drift_threshold: float = Field(default=0.05, alias="MONITOR_DRIFT_THRESHOLD")
    missing_threshold: float = Field(default=0.10, alias="MONITOR_MISSING_THRESHOLD")
    schema_strict: bool = Field(default=True, alias="MONITOR_SCHEMA_STRICT")


class AlertSettings(BaseSettings):
    """Alert configuration."""

    model_config = SettingsConfigDict(env_prefix="ALERT_")

    email_enabled: bool = Field(default=False, alias="ALERT_EMAIL_ENABLED")
    slack_enabled: bool = Field(default=False, alias="ALERT_SLACK_ENABLED")
    log_only: bool = Field(default=True, alias="ALERT_LOG_ONLY")


class APISettings(BaseSettings):
    """API server configuration."""

    model_config = SettingsConfigDict(env_prefix="API_")

    host: str = Field(default="0.0.0.0", alias="API_HOST")  # noqa: S104
    port: int = Field(default=8000, alias="API_PORT")
    debug: bool = Field(default=False, alias="API_DEBUG")


class AppSettings(BaseSettings):
    """Root settings aggregating all sub-configurations."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data: DataSettings = Field(default_factory=DataSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    monitor: MonitorSettings = Field(default_factory=MonitorSettings)
    alert: AlertSettings = Field(default_factory=AlertSettings)
    api: APISettings = Field(default_factory=APISettings)

    project_root: Path = PROJECT_ROOT


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings singleton."""
    return AppSettings()
