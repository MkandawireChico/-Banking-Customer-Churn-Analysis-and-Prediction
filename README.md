# Banking Customer Intelligence Platform

**A data-driven banking analytics and decision-support platform built on a large, linked international fintech dataset.**



## Project direction

This repository is being upgraded from its earlier Malawi-focused synthetic churn demonstration into a broader international banking intelligence project using **COFINFAD**, a published Colombian fintech dataset.

The published source describes 48,723 customer profiles and 3,159,157 transaction records collected over 2023, with customer demographics, product holdings, digital engagement, satisfaction indicators and transaction activity. Monetary values are in **Colombian pesos (COP)**. The project will retain that geography and currency in all source-level analysis; it will not relabel Colombian records as Malawi customers or convert them into fictitious local bank records. See [Data Foundation](docs/DATA_FOUNDATION.md) for provenance, source limitations and licensing notes.



## Current upgrade status

**In progress — data foundation scaffold committed; source ingestion and validation are the next gate.**

The existing Streamlit retention command centre is still the legacy application and currently uses a generated synthetic customer cohort. It remains available while the new data foundation is being built. The live site must not yet be described as running on COFINFAD.

- [Open the current legacy Streamlit application](https://banking-customer-churn-command-centre.streamlit.app/)
- [View the repository](https://github.com/MkandawireChico/-Banking-Customer-Churn-Analysis-and-Prediction)
- [View the COFINFAD source record](https://data.mendeley.com/datasets/mhb4zn3258/1)
- [Read the related data article](https://doi.org/10.1016/j.dib.2026.112484)

## Data foundation

The source is distributed as two related tables:

| Source table | Published scale | Grain |
|---|---:|---|
| Customer profiles | 48,723 rows | One row per customer |
| Transaction history | 3,159,157 rows | One row per transaction |

The source tables are linked by `customer_id`. They remain separate at source grain and will be transformed into compressed Parquet tables for efficient analytics. DuckDB will support SQL queries over the Parquet data without requiring the full transaction history to be loaded into the Streamlit process.

### Download and validate

Run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/download_cofinfad.py
python scripts/validate_cofinfad.py
python scripts/build_cofinfad_warehouse.py
```

The downloader verifies the SHA-256 checksums published for the source files. The validator checks table structure, identifiers, date and amount parsing, missingness and customer-to-transaction referential integrity. The warehouse builder creates compressed Parquet tables and a DuckDB catalog.

Raw source files, the DuckDB database and full Parquet extracts are excluded from Git. See [data/README.md](data/README.md).

## Important modelling integrity rule

The published customer table contains a `churn_probability` field, described as a derived probability indicator. That field is not automatically a verified observed churn outcome. The new project will not use it as a supervised target or report model accuracy against it unless a documented outcome definition and prediction horizon are established.

The first analytical release will focus on source validation, portfolio intelligence, transaction behaviour, customer engagement, product adoption, satisfaction, segmentation and clearly labelled risk indicators. Supervised churn modelling will be added only when the target can be defended. This prevents circular modelling and misleading performance claims.

## Planned workspaces

1. **Executive Intelligence** — portfolio scale, customer activity, transaction value and monthly trends.
2. **Customer 360** — customer profile, product holdings, engagement, satisfaction and linked transaction history.
3. **Transaction Intelligence** — transaction patterns, seasonality, transaction types, value distributions and activity concentration.
4. **Customer Segmentation** — behavioural and value-based segments with transparent definitions.
5. **Retention & Engagement** — inactivity, declining activity, product depth and source-provided churn-risk indicators, clearly distinguished.
6. **Customer Experience** — satisfaction, NPS, feedback and support interaction analysis.
7. **Data & Model Governance** — provenance, data quality, lineage, target definitions, model validation and monitoring.

## Technology direction

- Python, Pandas and DuckDB
- Parquet for compressed analytical storage
- Streamlit for the interactive desktop-first application
- Plotly for interactive business visualisation
- Scikit-learn for validated statistical and machine-learning workflows
- Automated data and analytical tests

## Repository map

```text
dashboard/                  Existing Streamlit application
data/                       Data policies and local-only source/warehouse artifacts
docs/DATA_FOUNDATION.md     Dataset provenance, grain, licensing and modelling rules
scripts/download_cofinfad.py
scripts/validate_cofinfad.py
scripts/build_cofinfad_warehouse.py
scripts/                       Existing and new reproducible pipelines
src/                        Reusable analytical and modelling modules
tests/                      Automated tests
notebooks/                  Research and exploratory analysis
```

## Source citation

Muñoz Guerrero, L. E., Ceballos, Y. F., & Trejos Rojas, L. D. (2026). *A comprehensive dataset of customer behavior in Latin American Fintech: 12-month transactional and demographic data for churn analysis*. Data in Brief, 65, 112484. https://doi.org/10.1016/j.dib.2026.112484

Muñoz Guerrero, L. E., Ceballos, Y. F., & Trejos Rojas, L. D. *COFINFAD: Colombian Fintech Financial Analytics Dataset* [Data set]. Mendeley Data. https://doi.org/10.17632/mhb4zn3258.1

## Responsible use

The data publisher describes the dataset as anonymized. This project does not attempt re-identification. Source geography, currency, definitions and limitations will be preserved. The dataset's provenance is based on the published record and has not been independently audited by this project. No claims about real-world bank performance, causality or production readiness will be made from observational data alone.

---

**Chico Mkandawire** · Banking Intelligence & Decision Support
