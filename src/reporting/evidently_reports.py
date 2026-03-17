"""Evidently-based monitoring reports.

Generates data drift, data quality, and target drift reports
using the Evidently library for rich HTML visualisation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from loguru import logger

try:
    from evidently.metric_preset import (
        DataDriftPreset,
        DataQualityPreset,
        TargetDriftPreset,
    )
    from evidently.report import Report

    EVIDENTLY_AVAILABLE = True
except ImportError:
    EVIDENTLY_AVAILABLE = False
    logger.warning("Evidently not installed — reports will use fallback")


class EvidentlyReportGenerator:
    """Generate monitoring reports using Evidently."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_drift_report(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        period: str = "",
    ) -> Path | None:
        """Generate data drift report."""
        if not EVIDENTLY_AVAILABLE:
            logger.warning("Skipping Evidently drift report (not installed)")
            return None

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)

        filename = f"drift_report_{period}.html" if period else "drift_report.html"
        path = self.output_dir / filename
        report.save_html(str(path))
        logger.info("Drift report saved: {}", path)
        return path

    def generate_quality_report(
        self,
        current: pd.DataFrame,
        reference: pd.DataFrame | None = None,
        period: str = "",
    ) -> Path | None:
        """Generate data quality report."""
        if not EVIDENTLY_AVAILABLE:
            logger.warning("Skipping Evidently quality report (not installed)")
            return None

        report = Report(metrics=[DataQualityPreset()])
        report.run(reference_data=reference, current_data=current)

        filename = f"quality_report_{period}.html" if period else "quality_report.html"
        path = self.output_dir / filename
        report.save_html(str(path))
        logger.info("Quality report saved: {}", path)
        return path

    def generate_target_report(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        period: str = "",
    ) -> Path | None:
        """Generate target drift report."""
        if not EVIDENTLY_AVAILABLE:
            logger.warning("Skipping Evidently target report (not installed)")
            return None

        report = Report(metrics=[TargetDriftPreset()])
        report.run(reference_data=reference, current_data=current)

        filename = f"target_report_{period}.html" if period else "target_report.html"
        path = self.output_dir / filename
        report.save_html(str(path))
        logger.info("Target report saved: {}", path)
        return path

    def generate_all(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        period: str = "",
    ) -> dict[str, Path | None]:
        """Generate all report types."""
        return {
            "drift": self.generate_drift_report(reference, current, period),
            "quality": self.generate_quality_report(current, reference, period),
            "target": self.generate_target_report(reference, current, period),
        }
