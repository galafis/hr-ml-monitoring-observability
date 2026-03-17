# Operational Runbook — HR ML Model Monitoring

## 1. Overview

This runbook covers operational procedures for monitoring the HR Turnover Prediction model in production. It defines alert escalation paths, investigation procedures, and remediation steps.

## 2. Monitoring Architecture

| Component | What It Monitors | Check Frequency |
|-----------|-----------------|-----------------|
| Drift Detector | Feature distributions (KS/Chi²) | Daily/Weekly |
| Schema Validator | Column types, allowed values, ranges | Every data ingestion |
| Data Quality Checker | Missingness, outliers, summary stats | Every data ingestion |
| Prediction Monitor | Output distribution shift | Daily |
| Target Monitor | Actual turnover rate vs. baseline | Weekly (when labels available) |

## 3. Alert Levels & Response Times

| Level | Description | Response Time | Escalation |
|-------|-------------|---------------|------------|
| INFO | Informational, no action needed | N/A | None |
| WARNING | Investigate within SLA | 24 hours | ML Engineer |
| CRITICAL | Immediate investigation required | 4 hours | ML Lead + Data Team |

## 4. Common Scenarios & Remediation

### 4.1 Data Drift Detected (WARNING)

**Symptoms**: 20-50% of features show distribution shift (p < 0.05)

**Investigation Steps**:
1. Check which features drifted: `GET /api/v1/monitoring/latest`
2. Verify upstream data source hasn't changed schema
3. Check if drift correlates with business events (reorgs, hiring waves, seasonal)
4. Compare feature distributions visually in Evidently report

**Remediation**:
- If drift is expected (seasonal): document and adjust thresholds
- If drift is unexpected: investigate data pipeline, check for ETL bugs
- If drift is persistent (>2 weeks): schedule model retraining

### 4.2 Severe Data Drift (CRITICAL)

**Symptoms**: >50% of features drifted, prediction distribution shifted

**Investigation Steps**:
1. **STOP** using model predictions for decisions
2. Check data pipeline health (ETL logs, source system status)
3. Verify schema hasn't changed upstream
4. Run schema validation: check for new categories, missing columns
5. Compare prediction distributions between reference and current

**Remediation**:
- If data pipeline broken: fix pipeline, backfill data
- If genuine population shift: retrain model on recent data
- If schema changed: update preprocessor and retrain
- Consider fallback to rule-based system while model is retrained

### 4.3 Schema Validation Failed (CRITICAL)

**Symptoms**: Missing columns, wrong data types, unexpected categories

**Investigation Steps**:
1. Check which columns failed: review SchemaReport violations
2. Trace back to data source: which system produced this data?
3. Check for upstream schema migrations or API changes
4. Verify data pipeline transformation logic

**Remediation**:
- Missing columns: check ETL mapping, contact data source owner
- Wrong types: fix type casting in pipeline
- Unexpected categories: add to allowed values OR fix data source
- Negative salaries/impossible values: add validation in pipeline

### 4.4 High Missing Data Rate (WARNING)

**Symptoms**: >10% missing values in key features

**Investigation Steps**:
1. Identify which columns have increased missingness
2. Check if pattern is random (MCAR) or systematic (MAR/MNAR)
3. Verify data collection process hasn't changed
4. Check if specific departments/locations have more missing data

**Remediation**:
- If source system issue: coordinate fix with data owner
- If collection process changed: update imputation strategy
- If systematic: consider removing feature or using different imputation
- Update model to handle missing values more robustly

### 4.5 Prediction Drift Without Data Drift

**Symptoms**: Model output distribution shifted but input features stable

**Investigation Steps**:
1. Check for subtle interactions between features
2. Verify model file hasn't been corrupted
3. Check if preprocessing pipeline changed
4. Look for edge cases in feature engineering

**Remediation**:
- Retrain model on recent data
- Investigate feature engineering pipeline
- Consider adding interaction monitoring

### 4.6 Target Drift (Turnover Rate Changed)

**Symptoms**: Actual turnover rate significantly different from training baseline

**Investigation Steps**:
1. Verify labels are being collected correctly
2. Check if business context changed (layoffs, reorgs, market shifts)
3. Compare across departments — is drift localised?
4. Check model calibration: are probabilities still well-calibrated?

**Remediation**:
- If business context changed: retrain with recent labels
- If localised: consider department-specific models
- Update decision threshold if base rate changed significantly

## 5. Model Retraining Protocol

When retraining is triggered:

1. **Collect Data**: Gather last 6-12 months of labelled data
2. **Validate Quality**: Run schema + quality checks on training data
3. **Train New Model**: Use same pipeline, log to MLflow
4. **Evaluate**: Compare new vs. old model on holdout set
5. **Shadow Deploy**: Run new model in parallel for 1-2 weeks
6. **Promote**: Switch to new model if metrics improve or hold
7. **Update Reference**: Regenerate reference statistics for monitoring

## 6. Escalation Contacts

| Role | Responsibility |
|------|----------------|
| ML Engineer (on-call) | First responder for all alerts |
| ML Tech Lead | Escalation for CRITICAL alerts |
| Data Engineering | Data pipeline issues |
| HR Analytics Lead | Business context questions |
| Platform/DevOps | Infrastructure issues |

## 7. Monitoring Dashboard

- **URL**: `http://localhost:8501` (Streamlit)
- **API Health**: `GET /api/v1/health`
- **Latest Report**: `GET /api/v1/monitoring/latest`
- **Drift Details**: `GET /api/v1/monitoring/drift/{month}`
