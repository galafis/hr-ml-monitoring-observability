"""Tests for the FastAPI endpoints."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client() -> Generator[TestClient, None, None]:
    """Test client with lifespan triggered."""
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    """Tests for /api/v1/health."""

    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True

    def test_health_has_uptime(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        data = resp.json()
        assert data["uptime_seconds"] >= 0


class TestMonitoringEndpoint:
    """Tests for /api/v1/monitoring/latest."""

    def test_monitoring_returns_data(self, client: TestClient) -> None:
        resp = client.get("/api/v1/monitoring/latest")
        assert resp.status_code == 200
        data = resp.json()
        assert "overall_healthy" in data
        assert "total_alerts" in data
        assert "drift_summaries" in data
        assert "quality_summaries" in data
        assert "schema_summaries" in data

    def test_monitoring_has_3_months(self, client: TestClient) -> None:
        resp = client.get("/api/v1/monitoring/latest")
        data = resp.json()
        assert len(data["drift_summaries"]) == 3
        assert len(data["quality_summaries"]) == 3

    def test_drift_summaries_structure(self, client: TestClient) -> None:
        resp = client.get("/api/v1/monitoring/latest")
        data = resp.json()
        for ds in data["drift_summaries"]:
            assert "month" in ds
            assert "drift_ratio" in ds
            assert "severity" in ds
            assert 0.0 <= ds["drift_ratio"] <= 1.0

    def test_month_3_has_drift(self, client: TestClient) -> None:
        resp = client.get("/api/v1/monitoring/latest")
        data = resp.json()
        month_3 = [d for d in data["drift_summaries"] if d["month"] == 3]
        assert len(month_3) == 1
        assert month_3[0]["drifted_features"] > 0

    def test_alerts_present(self, client: TestClient) -> None:
        resp = client.get("/api/v1/monitoring/latest")
        data = resp.json()
        assert isinstance(data["alerts"], list)
