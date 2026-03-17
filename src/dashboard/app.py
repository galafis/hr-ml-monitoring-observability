"""Streamlit dashboard for ML Monitoring & Observability.

Displays drift trends, data quality metrics, schema violations,
and alert history across production months.

Run: streamlit run src/dashboard/app.py --server.port 8501
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config.settings import get_settings
from src.data.generator import HRDataGenerator
from src.data.model_trainer import TurnoverModelTrainer
from src.monitoring.runner import MonitoringSummary, run_monitoring

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="HR ML Monitoring",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@st.cache_resource
def load_monitoring() -> MonitoringSummary:
    """Run or load monitoring results."""
    settings = get_settings()
    data_dir = settings.project_root / "data" / "raw"
    model_dir = settings.project_root / "models"

    # Generate if needed
    if not (data_dir / "training_data.csv").exists():
        gen = HRDataGenerator(
            n_employees=settings.data.num_employees,
            seed=settings.data.seed,
        )
        gen.save_all(data_dir)

    if not (model_dir / "turnover_model.joblib").exists():
        train_df = pd.read_csv(data_dir / "training_data.csv")
        trainer = TurnoverModelTrainer()
        trainer.train(train_df)
        trainer.save(model_dir)

    return run_monitoring(data_dir, model_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Render the monitoring dashboard."""
    st.title("📊 HR ML Monitoring & Observability")
    st.markdown(
        "Production monitoring for the **Turnover Prediction** model: "
        "drift detection, data quality, schema validation, and alerting."
    )

    summary = load_monitoring()

    # --- Sidebar ---
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Page",
        ["Overview", "Drift Analysis", "Data Quality", "Schema Validation", "Alerts"],
    )

    # Overall health indicator
    if summary.overall_healthy:
        st.sidebar.success("System: HEALTHY")
    else:
        st.sidebar.error(f"System: {len(summary.alerts)} ALERTS")

    if page == "Overview":
        _render_overview(summary)
    elif page == "Drift Analysis":
        _render_drift(summary)
    elif page == "Data Quality":
        _render_quality(summary)
    elif page == "Schema Validation":
        _render_schema(summary)
    else:
        _render_alerts(summary)


def _render_overview(summary: MonitoringSummary) -> None:
    """Overview page with KPIs and trend."""
    st.subheader("Monitoring Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Months Monitored", len(summary.monthly_results))
    col2.metric("Total Alerts", len(summary.alerts))
    critical = sum(1 for a in summary.alerts if a["level"] == "critical")
    col3.metric("Critical Alerts", critical)
    col4.metric(
        "System Health",
        "Healthy" if summary.overall_healthy else "Degraded",
    )

    # Drift trend chart
    if summary.monthly_results:
        months = [r.month for r in summary.monthly_results]
        drift_ratios = [r.drift_report.drift_ratio for r in summary.monthly_results]
        missing_rates = [
            r.quality_report.overall_missing_rate for r in summary.monthly_results
        ]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=months, y=drift_ratios,
            name="Drift Ratio", mode="lines+markers",
            line={"color": "#E74C3C", "width": 3},
        ))
        fig.add_trace(go.Scatter(
            x=months, y=missing_rates,
            name="Missing Rate", mode="lines+markers",
            line={"color": "#3498DB", "width": 3},
        ))
        fig.add_hline(
            y=0.2, line_dash="dash",
            annotation_text="Warning Threshold",
            line_color="orange",
        )
        fig.add_hline(
            y=0.5, line_dash="dash",
            annotation_text="Critical Threshold",
            line_color="red",
        )
        fig.update_layout(
            title="Monitoring Trends Over Production Months",
            xaxis_title="Production Month",
            yaxis_title="Rate",
            height=400,
            yaxis_range=[0, 1],
        )
        st.plotly_chart(fig, use_container_width=True)


def _render_drift(summary: MonitoringSummary) -> None:
    """Drift analysis page."""
    st.subheader("Data & Prediction Drift")

    for result in summary.monthly_results:
        dr = result.drift_report
        with st.expander(
            f"Month {result.month} — {dr.drifted_features}/{dr.total_features} "
            f"drifted ({dr.overall_severity.value})",
            expanded=result.month == len(summary.monthly_results),
        ):
            c1, c2, c3 = st.columns(3)
            c1.metric("Drift Ratio", f"{dr.drift_ratio:.0%}")
            c2.metric("Severity", dr.overall_severity.value.title())
            pred_drifted = dr.prediction_drift.is_drifted if dr.prediction_drift else False
            c3.metric("Prediction Drift", "Yes" if pred_drifted else "No")

            if dr.feature_results:
                rows = [{
                    "Feature": r.feature,
                    "Test": r.test_name,
                    "Statistic": r.statistic,
                    "p-value": r.p_value,
                    "Drifted": "Yes" if r.is_drifted else "No",
                    "Severity": r.severity.value,
                } for r in sorted(dr.feature_results, key=lambda x: x.p_value)]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

                # Bar chart of drift statistics
                drifted = [r for r in dr.feature_results if r.is_drifted]
                if drifted:
                    fig = px.bar(
                        x=[r.feature for r in drifted],
                        y=[r.statistic for r in drifted],
                        color=[r.severity.value for r in drifted],
                        labels={"x": "Feature", "y": "Test Statistic"},
                        title="Drifted Features",
                    )
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)


def _render_quality(summary: MonitoringSummary) -> None:
    """Data quality page."""
    st.subheader("Data Quality Monitoring")

    for result in summary.monthly_results:
        qr = result.quality_report
        with st.expander(
            f"Month {result.month} — "
            f"Missing: {qr.overall_missing_rate:.1%}, "
            f"Outliers: {qr.overall_outlier_rate:.1%}",
            expanded=True,
        ):
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows", f"{qr.n_rows:,}")
            c2.metric("Missing Rate", f"{qr.overall_missing_rate:.2%}")
            c3.metric("Has Issues", "Yes" if qr.has_quality_issues else "No")

            if qr.missingness:
                miss_rows = [{
                    "Column": m.column,
                    "Missing Count": m.missing_count,
                    "Missing Rate": f"{m.missing_rate:.2%}",
                    "Exceeds Threshold": "Yes" if m.exceeds_threshold else "No",
                } for m in qr.missingness if m.missing_count > 0]
                if miss_rows:
                    st.markdown("**Missingness**")
                    st.dataframe(pd.DataFrame(miss_rows), use_container_width=True)


def _render_schema(summary: MonitoringSummary) -> None:
    """Schema validation page."""
    st.subheader("Schema Validation")

    for result in summary.monthly_results:
        sr = result.schema_report
        status = "Valid" if sr.is_valid else "INVALID"
        with st.expander(
            f"Month {result.month} — {status} "
            f"({sr.n_violations} violations)",
            expanded=not sr.is_valid,
        ):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Valid", status)
            c2.metric("Critical", sr.n_critical)
            c3.metric("Errors", sr.n_errors)
            c4.metric("Warnings", sr.n_warnings)

            if sr.violations:
                rows = [{
                    "Column": v.column,
                    "Check": v.check_type,
                    "Expected": v.expected,
                    "Actual": v.actual,
                    "Severity": v.severity.value,
                    "Affected": v.n_affected,
                } for v in sr.violations]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)


def _render_alerts(summary: MonitoringSummary) -> None:
    """Alert history page."""
    st.subheader("Alert History")

    if not summary.alerts:
        st.success("No alerts generated. System is healthy.")
        return

    for alert in summary.alerts:
        level = alert["level"]
        if level == "critical":
            st.error(f"**[CRITICAL]** Month {alert['month']} — {alert['message']}")
        elif level == "warning":
            st.warning(f"**[WARNING]** Month {alert['month']} — {alert['message']}")
        else:
            st.info(f"**[INFO]** Month {alert['month']} — {alert['message']}")

    # Summary table
    rows = [{
        "Month": a["month"],
        "Type": a["type"],
        "Level": a["level"],
        "Message": a["message"],
    } for a in summary.alerts]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    main()
