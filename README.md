# HR ML Monitoring & Observability

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Evidently](https://img.shields.io/badge/Evidently-0.4%2B-6C4BEF)](https://evidentlyai.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Português](#português) | [English](#english)

---

## Português

### Sumário Executivo

Sistema de **monitoramento e observabilidade** para modelos de Machine Learning em People Analytics. Simula um cenário realista de produção com 3 meses de dados progressivamente degradados, detectando **data drift**, **prediction drift**, **target drift**, violações de schema e problemas de qualidade de dados. Inclui alertas automatizados, runbook operacional e dashboards interativos.

### Problema de Negócio

Modelos de ML em produção **degradam silenciosamente**. Em People Analytics, isso é especialmente perigoso:
- Um modelo de turnover com drift pode **classificar erroneamente** 30%+ dos colaboradores de alto risco
- Decisões de retenção baseadas em predições desatualizadas desperdiçam **R$ 50-200k por falso negativo**
- Sem monitoramento, a degradação só é descoberta **meses depois**, quando o dano já foi feito

Referências:
- Sculley et al. (2015): "Hidden Technical Debt in Machine Learning Systems" (NIPS)
- Rabanser et al. (2019): "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift"

### O Que Pode Dar Errado em Sistemas de ML para RH

```mermaid
mindmap
  root((ML em Produção:<br>O Que Pode Dar Errado))
    Data Drift
      Mudança demográfica
      Reestruturações
      Novas políticas de RH
      Sazonalidade
    Prediction Drift
      Distribuição de output muda
      Modelo descalibrado
      Features corrompidas
    Target Drift
      Turnover real mudou
      Definição de attrition mudou
      Layoffs vs. voluntary
    Schema Issues
      Colunas faltantes
      Tipos errados
      Categorias inesperadas
      ETL quebrado
    Data Quality
      Valores faltantes
      Outliers impossíveis
      Salários negativos
      Duplicatas
```

### Arquitetura

```mermaid
graph TB
    subgraph Data Layer
        A[Synthetic Generator<br>2000 employees] --> B[Training Data<br>12 months]
        A --> C1[Prod Month 1<br>Stable]
        A --> C2[Prod Month 2<br>Moderate Drift]
        A --> C3[Prod Month 3<br>Severe Drift]
    end

    subgraph Model
        B --> D[Random Forest<br>+ Reference Stats]
    end

    subgraph Monitoring Pipeline
        C1 --> E[Drift Detector<br>KS + Chi²]
        C2 --> E
        C3 --> E
        C1 --> F[Schema Validator<br>Types + Ranges]
        C2 --> F
        C3 --> F
        C1 --> G[Quality Checker<br>Missing + Outliers]
        C2 --> G
        C3 --> G
        D --> H[Prediction Monitor<br>Output Distribution]
    end

    subgraph Reporting
        E --> I[Alert Engine]
        F --> I
        G --> I
        H --> I
        I --> J[JSON Report]
        I --> K[Evidently HTML]
    end

    subgraph Serving
        J --> L[FastAPI :8000]
        J --> M[Streamlit :8501]
    end
```

### Modelo de Dados

**Dataset Sintético**: 2000 colaboradores, 15+ features com correlações realistas.

| Feature | Tipo | Distribuição | Range |
|---------|------|-------------|-------|
| age | int | normal(35,8) | 22-62 |
| gender | cat | 48/48/4% M/F/NB | — |
| department | cat | 10 departamentos | — |
| education_level | cat | 15/45/30/10% | — |
| tenure_years | float | exponential(4) | 0-20 |
| monthly_salary | float | lognormal, dept-adjusted | 2k-25k |
| satisfaction_score | float | normal(3.5,0.8) | 1-5 |
| performance_rating | float | normal(3.5,0.7) | 1-5 |
| overtime_hours_monthly | float | exponential(10) | 0-80 |
| distance_from_home_km | float | uniform | 1-80 |
| num_projects | int | poisson(4) | 1-12 |
| last_promotion_years | float | exponential(3) | 0-15 |
| training_hours_yearly | float | normal(40,15) | 0-120 |
| work_life_balance | int | ordinal | 1-4 |
| manager_rating | float | normal(3.5,0.8) | 1-5 |
| **left** (target) | int | ~20% logistic | 0/1 |

**Simulação de Drift**:

| Mês | Drift Factor | Efeito | Missing | Schema Errors |
|-----|-------------|--------|---------|---------------|
| 1 | 0.0 | Estável (distribuição = treino) | Não | Não |
| 2 | 0.4 | Moderado (workforce mais velha, menos satisfeita) | ~5-13% | Não |
| 3 | 0.8 | Severo (distribuições muito diferentes) | ~5-18% | Sim (dept inválido, salário negativo) |

### Metodologia

1. **Geração de Dados**: Faker + NumPy com distribuições parametrizáveis e drift controlado
2. **Modelo Baseline**: Random Forest (100 trees, balanced, via Pipeline com StandardScaler + OneHotEncoder)
3. **Drift Detection**: Kolmogorov-Smirnov (numérico), Chi-Squared (categórico), Z-test de proporções (target)
4. **Schema Validation**: Verificação de colunas, tipos, valores permitidos, ranges numéricos
5. **Data Quality**: Taxa de missingness por coluna, detecção de outliers via IQR, estatísticas descritivas
6. **Alerting**: Engine com 3 níveis (INFO/WARNING/CRITICAL), thresholds configuráveis

### Resultados

**Modelo Baseline** (treino):

| Métrica | Valor |
|---------|-------|
| ROC-AUC | ~0.72 |
| F1 (weighted) | ~0.75 |
| Turnover Rate | ~20% |

**Monitoramento por Mês**:

| Mês | Features Drifted | Drift Ratio | Missing Rate | Schema Valid | Alertas |
|-----|-----------------|-------------|--------------|-------------|---------|
| 1 | 0-2 | ~0-15% | 0% | Sim | 0 |
| 2 | 5-8 | ~30-60% | ~3-8% | Sim | 1-2 (WARNING) |
| 3 | 10+ | ~70-100% | ~5-15% | Não | 3+ (CRITICAL) |

### Limitações

- Dados sintéticos — drift simulado é mais previsível que drift real
- Modelo baseline simples (RF) — em produção, modelos são mais complexos
- Testes estatísticos sensíveis ao tamanho da amostra (poucos dados = menos detecção)
- Schema validation não cobre todas as possíveis falhas de ETL
- Alertas apenas via log — integração real requer Slack/PagerDuty/email

### Considerações Éticas

- **Viés no modelo**: Monitoramento deve incluir métricas de fairness por subgrupo (gênero, departamento)
- **Decisões automatizadas**: Modelo de turnover NÃO deve ser usado sozinho para decisões de RH
- **Transparência**: Alertas de drift devem ser comunicados aos stakeholders, não apenas à equipe técnica
- **Privacidade**: Dados reais requerem LGPD compliance; este projeto usa apenas dados sintéticos
- **Responsabilidade**: Runbook define escalação clara — humano sempre na decisão final

### Como Executar

```bash
# Clonar e instalar
git clone https://github.com/galafis/hr-ml-monitoring-observability.git
cd hr-ml-monitoring-observability
make install

# Gerar dados + treinar modelo + monitorar
make data
make train
make monitor

# Rodar API
make run-api      # http://localhost:8000/docs

# Rodar Dashboard
make run-ui       # http://localhost:8501

# Testes e linting
make test
make lint

# Docker
make docker-build
make docker-up    # API :8000 + Dashboard :8501
```

### Pontos para Entrevista

- **"Por que monitoramento é crítico?"**: "Um modelo de turnover com drift pode gerar falsos negativos — colaboradores que vão sair mas o modelo diz que ficarão. O custo de cada falso negativo é 50-200% do salário anual."
- **"Como detectar drift?"**: "Uso KS test para features numéricas e Chi² para categóricas, com p-value < 0.05 como threshold. Complemento com prediction drift (distribuição de output) e target drift (taxa real de turnover)."
- **"Quando retreinar?"**: "Quando drift persiste por >2 semanas OU prediction drift detectado OU métricas de negócio degradam. Nunca retreinar em reação a um único alerta."
- **"Runbook?"**: "Define severidades (INFO/WARNING/CRITICAL), tempos de resposta (24h/4h), escalação (ML Engineer → ML Lead → Data Team), e procedimentos de remediação por cenário."

### Posicionamento no Portfólio

Este projeto demonstra competências em:
- **MLOps**: Monitoramento de modelos em produção, drift detection, observabilidade
- **Statistical Testing**: KS test, Chi-squared, Z-test de proporções
- **Data Engineering**: Schema validation, data quality checks, pipeline monitoring
- **Incident Response**: Runbook operacional, alerting, escalation paths
- **People Analytics**: Aplicação em domínio de RH com considerações éticas

### Conexão com HR Tech

- **TOTVS RH People Analytics**: Módulo de Retenção Preditiva — monitoramento das features do módulo de Clima & Engajamento para detectar drift quando políticas de RH mudam
- **Workday**: Prism Analytics — integração com pipelines de dados que alimentam modelos preditivos, validação de schema nas APIs REST
- **SAP SuccessFactors**: People Analytics Scenarios — monitoramento de modelos de attrition risk integrados ao módulo de Workforce Planning

### Impacto de Negócio

| Cenário | Sem Monitoramento | Com Monitoramento |
|---------|------------------|-------------------|
| Tempo para detectar degradação | 3-6 meses | < 24 horas |
| Falsos negativos (miss de turnover) | 30%+ após drift | < 10% (com retreino) |
| Custo por colaborador perdido evitável | R$ 50-200k | Mitigado |
| Confiança do RH no modelo | Erosão gradual | Mantida via transparência |

---

## English

### Executive Summary

**Monitoring and observability system** for Machine Learning models in People Analytics. Simulates a realistic production scenario with 3 months of progressively degraded data, detecting **data drift**, **prediction drift**, **target drift**, schema violations, and data quality issues. Includes automated alerts, operational runbook, and interactive dashboards.

### Business Problem

ML models in production **silently degrade**. In People Analytics, this is especially dangerous:
- A turnover model with drift can **misclassify** 30%+ of high-risk employees
- Retention decisions based on stale predictions waste **$10-50k per false negative**
- Without monitoring, degradation is only discovered **months later**, after damage is done

References:
- Sculley et al. (2015): "Hidden Technical Debt in Machine Learning Systems" (NIPS)
- Rabanser et al. (2019): "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift"

### What Can Go Wrong in HR ML Systems

```mermaid
mindmap
  root((ML in Production:<br>What Can Go Wrong))
    Data Drift
      Demographic changes
      Restructurings
      New HR policies
      Seasonality
    Prediction Drift
      Output distribution shifts
      Uncalibrated model
      Corrupted features
    Target Drift
      Actual turnover changed
      Attrition definition changed
      Layoffs vs. voluntary
    Schema Issues
      Missing columns
      Wrong types
      Unexpected categories
      Broken ETL
    Data Quality
      Missing values
      Impossible outliers
      Negative salaries
      Duplicates
```

### Architecture

```mermaid
graph TB
    subgraph Data Layer
        A[Synthetic Generator<br>2000 employees] --> B[Training Data<br>12 months]
        A --> C1[Prod Month 1<br>Stable]
        A --> C2[Prod Month 2<br>Moderate Drift]
        A --> C3[Prod Month 3<br>Severe Drift]
    end

    subgraph Model
        B --> D[Random Forest<br>+ Reference Stats]
    end

    subgraph Monitoring Pipeline
        C1 --> E[Drift Detector<br>KS + Chi²]
        C2 --> E
        C3 --> E
        C1 --> F[Schema Validator<br>Types + Ranges]
        C2 --> F
        C3 --> F
        C1 --> G[Quality Checker<br>Missing + Outliers]
        C2 --> G
        C3 --> G
        D --> H[Prediction Monitor<br>Output Distribution]
    end

    subgraph Reporting
        E --> I[Alert Engine]
        F --> I
        G --> I
        H --> I
        I --> J[JSON Report]
        I --> K[Evidently HTML]
    end

    subgraph Serving
        J --> L[FastAPI :8000]
        J --> M[Streamlit :8501]
    end
```

### Data Model

**Synthetic Dataset**: 2000 employees, 15+ features with realistic correlations.

| Feature | Type | Distribution | Range |
|---------|------|-------------|-------|
| age | int | normal(35,8) | 22-62 |
| gender | cat | 48/48/4% M/F/NB | — |
| department | cat | 10 departments | — |
| education_level | cat | 15/45/30/10% | — |
| tenure_years | float | exponential(4) | 0-20 |
| monthly_salary | float | lognormal, dept-adjusted | 2k-25k |
| satisfaction_score | float | normal(3.5,0.8) | 1-5 |
| performance_rating | float | normal(3.5,0.7) | 1-5 |
| overtime_hours_monthly | float | exponential(10) | 0-80 |
| distance_from_home_km | float | uniform | 1-80 |
| num_projects | int | poisson(4) | 1-12 |
| last_promotion_years | float | exponential(3) | 0-15 |
| training_hours_yearly | float | normal(40,15) | 0-120 |
| work_life_balance | int | ordinal | 1-4 |
| manager_rating | float | normal(3.5,0.8) | 1-5 |
| **left** (target) | int | ~20% logistic | 0/1 |

**Drift Simulation**:

| Month | Drift Factor | Effect | Missing | Schema Errors |
|-------|-------------|--------|---------|---------------|
| 1 | 0.0 | Stable (distribution = training) | No | No |
| 2 | 0.4 | Moderate (older workforce, lower satisfaction) | ~5-13% | No |
| 3 | 0.8 | Severe (very different distributions) | ~5-18% | Yes (invalid dept, negative salary) |

### Methodology

1. **Data Generation**: Faker + NumPy with parameterised distributions and controlled drift
2. **Baseline Model**: Random Forest (100 trees, balanced, via Pipeline with StandardScaler + OneHotEncoder)
3. **Drift Detection**: Kolmogorov-Smirnov (numeric), Chi-Squared (categorical), proportions Z-test (target)
4. **Schema Validation**: Column presence, types, allowed values, numeric ranges
5. **Data Quality**: Per-column missingness rate, IQR outlier detection, summary statistics
6. **Alerting**: Engine with 3 levels (INFO/WARNING/CRITICAL), configurable thresholds

### Results

**Baseline Model** (training):

| Metric | Value |
|--------|-------|
| ROC-AUC | ~0.72 |
| F1 (weighted) | ~0.75 |
| Turnover Rate | ~20% |

**Monitoring by Month**:

| Month | Features Drifted | Drift Ratio | Missing Rate | Schema Valid | Alerts |
|-------|-----------------|-------------|--------------|-------------|--------|
| 1 | 0-2 | ~0-15% | 0% | Yes | 0 |
| 2 | 5-8 | ~30-60% | ~3-8% | Yes | 1-2 (WARNING) |
| 3 | 10+ | ~70-100% | ~5-15% | No | 3+ (CRITICAL) |

### Limitations

- Synthetic data — simulated drift is more predictable than real drift
- Simple baseline model (RF) — production models are more complex
- Statistical tests sensitive to sample size (small data = less detection)
- Schema validation doesn't cover all possible ETL failures
- Alerts only via log — real integration requires Slack/PagerDuty/email

### Ethical Considerations

- **Model bias**: Monitoring should include fairness metrics by subgroup (gender, department)
- **Automated decisions**: Turnover model should NOT be used alone for HR decisions
- **Transparency**: Drift alerts should be communicated to stakeholders, not just technical teams
- **Privacy**: Real data requires GDPR/LGPD compliance; this project uses synthetic data only
- **Accountability**: Runbook defines clear escalation — human always in the final decision

### How to Run

```bash
# Clone and install
git clone https://github.com/galafis/hr-ml-monitoring-observability.git
cd hr-ml-monitoring-observability
make install

# Generate data + train model + run monitoring
make data
make train
make monitor

# Run API
make run-api      # http://localhost:8000/docs

# Run Dashboard
make run-ui       # http://localhost:8501

# Tests and linting
make test
make lint

# Docker
make docker-build
make docker-up    # API :8000 + Dashboard :8501
```

### Interview Talking Points

- **"Why is monitoring critical?"**: "A turnover model with drift can generate false negatives — employees who will leave but the model says they'll stay. The cost of each false negative is 50-200% of annual salary."
- **"How to detect drift?"**: "I use KS test for numeric features and Chi² for categorical, with p-value < 0.05 as threshold. I complement with prediction drift (output distribution) and target drift (actual turnover rate)."
- **"When to retrain?"**: "When drift persists for >2 weeks OR prediction drift detected OR business metrics degrade. Never retrain in reaction to a single alert."
- **"Runbook?"**: "Defines severities (INFO/WARNING/CRITICAL), response times (24h/4h), escalation (ML Engineer → ML Lead → Data Team), and remediation procedures per scenario."

### Portfolio Positioning

This project demonstrates competencies in:
- **MLOps**: Production model monitoring, drift detection, observability
- **Statistical Testing**: KS test, Chi-squared, proportions Z-test
- **Data Engineering**: Schema validation, data quality checks, pipeline monitoring
- **Incident Response**: Operational runbook, alerting, escalation paths
- **People Analytics**: HR domain application with ethical considerations

### HR Tech Connection

- **TOTVS RH People Analytics**: Predictive Retention module — monitoring features from the Climate & Engagement module to detect drift when HR policies change
- **Workday**: Prism Analytics — integration with data pipelines feeding predictive models, schema validation on REST APIs
- **SAP SuccessFactors**: People Analytics Scenarios — monitoring attrition risk models integrated with Workforce Planning module

### Business Impact

| Scenario | Without Monitoring | With Monitoring |
|----------|-------------------|-----------------|
| Time to detect degradation | 3-6 months | < 24 hours |
| False negatives (missed turnover) | 30%+ after drift | < 10% (with retrain) |
| Cost per avoidable lost employee | $10-50k | Mitigated |
| HR trust in model | Gradual erosion | Maintained via transparency |

---

## Project Structure

```
hr-ml-monitoring-observability/
├── src/
│   ├── config/settings.py              # Pydantic BaseSettings
│   ├── data/
│   │   ├── generator.py                # Synthetic data + drift simulation
│   │   └── model_trainer.py            # RF pipeline + reference stats
│   ├── monitoring/
│   │   ├── drift_detector.py           # KS + Chi² + prediction/target drift
│   │   ├── schema_validator.py         # Column, type, value validation
│   │   ├── data_quality.py             # Missingness + outliers + stats
│   │   └── runner.py                   # Monitoring orchestrator
│   ├── reporting/
│   │   ├── evidently_reports.py        # Evidently HTML reports
│   │   ├── alert_engine.py             # Alert evaluation + dispatch
│   │   └── report_generator.py         # JSON report generator
│   ├── api/
│   │   ├── main.py                     # FastAPI application
│   │   ├── routes.py                   # API endpoints
│   │   └── schemas.py                  # Pydantic models
│   └── dashboard/app.py               # Streamlit monitoring UI
├── tests/                              # 80+ unit tests
├── docs/
│   ├── architecture/overview.md
│   └── runbook/operational_runbook.md
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.dashboard
├── docker-compose.yml
├── .github/workflows/ci.yml
├── Makefile
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── pyproject.toml
```

## Author

**Gabriel Demetrios Lafis** — Data Scientist & ML Engineer

## License

[MIT](LICENSE)
