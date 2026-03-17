"""Tests for the settings module."""

from __future__ import annotations

from pathlib import Path

from src.config.settings import (
    APISettings,
    AppSettings,
    DataSettings,
    ModelSettings,
    MonitorSettings,
    get_settings,
)


class TestSettings:
    """Tests for configuration settings."""

    def test_get_settings_returns_app_settings(self) -> None:
        settings = get_settings()
        assert isinstance(settings, AppSettings)

    def test_data_defaults(self) -> None:
        data = DataSettings()
        assert data.seed == 42
        assert data.num_employees == 2000
        assert data.training_months == 12
        assert data.production_months == 3

    def test_model_defaults(self) -> None:
        model = ModelSettings()
        assert model.model_type == "random_forest"
        assert model.threshold == 0.5

    def test_monitor_defaults(self) -> None:
        monitor = MonitorSettings()
        assert monitor.drift_threshold == 0.05
        assert monitor.missing_threshold == 0.10
        assert monitor.schema_strict is True

    def test_api_defaults(self) -> None:
        api = APISettings()
        assert api.host == "0.0.0.0"  # noqa: S104
        assert api.port == 8000

    def test_project_root_is_directory(self) -> None:
        settings = get_settings()
        assert isinstance(settings.project_root, Path)
        assert settings.project_root.exists()

    def test_settings_singleton(self) -> None:
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
