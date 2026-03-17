# Architecture Overview

## System Design

The HR ML Monitoring & Observability system provides production monitoring for turnover prediction models. It detects data drift, validates schemas, monitors data quality, and generates alerts with an operational runbook.

## Components

### 1. Data Layer (`src/data/`)
- **Generator**: Synthetic HR turnover dataset (2000 employees, 15+ features)
- **Model Trainer**: Random Forest pipeline with reference statistics for monitoring
- **Drift Simulation**: 3 production months with progressive drift (stable → moderate → severe)

### 2. Monitoring Layer (`src/monitoring/`)
- **Drift Detector**: KS tests (numeric), Chi-squared (categorical), prediction/target drift
- **Schema Validator**: Column presence, types, allowed values, numeric ranges
- **Data Quality**: Missingness analysis, IQR outlier detection, summary statistics
- **Runner**: Orchestrates all checks per production month

### 3. Reporting Layer (`src/reporting/`)
- **Evidently Reports**: HTML drift/quality/target reports (optional)
- **Alert Engine**: Evaluates monitoring results, classifies severity, dispatches alerts
- **Report Generator**: JSON summary for API and dashboard consumption

### 4. Serving Layer
- **FastAPI** (`src/api/`): `/health`, `/monitoring/latest` endpoints
- **Streamlit** (`src/dashboard/`): Interactive monitoring dashboard with 5 pages

## Data Flow

```
Training Data ──→ Model Trainer ──→ Trained Model + Reference Stats
      │                                        │
      ├──→ Production Month 1 (stable) ──→ Monitor ──→ Report
      ├──→ Production Month 2 (drift)  ──→ Monitor ──→ Report + Alerts
      └──→ Production Month 3 (severe) ──→ Monitor ──→ Report + Alerts
                                                           │
                                          ┌────────────────┤
                                          │                │
                                      API Routes      Dashboard
```

## Drift Simulation Design

| Month | Data Drift | Missing Values | Schema Errors | Expected Alerts |
|-------|-----------|----------------|---------------|-----------------|
| 1 | None | None | None | None |
| 2 | Moderate (40%) | ~5-13% | None | WARNING |
| 3 | Severe (80%) | ~5-18% | Yes | CRITICAL |

## Statistical Tests

| Feature Type | Test | Null Hypothesis | Threshold |
|-------------|------|-----------------|-----------|
| Numeric | Kolmogorov-Smirnov | Same distribution | p < 0.05 |
| Categorical | Chi-Squared | Same proportions | p < 0.05 |
| Predictions | Kolmogorov-Smirnov | Same output dist. | p < 0.05 |
| Target | Proportions Z-test | Same turnover rate | p < 0.05 |
