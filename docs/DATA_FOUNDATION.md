# Data Foundation — COFINFAD

## Decision

The international edition of Banking Customer Intelligence will use COFINFAD (Colombian Fintech Financial Analytics Dataset) as its primary source. The published dataset description reports:

- 48,723 customer profiles
- 3,159,157 transaction rows
- 57 variables across customer and transaction tables
- Observation period: 4 January to 29 December 2023
- Monetary unit: Colombian pesos (COP)
- Geographic scope: Colombia

The dataset is described by its authors as anonymized customer and transaction data collected from an operating fintech company's CRM, transaction systems, surveys and application analytics. This is the publisher's stated provenance; this repository does not independently audit the originating company's systems.

## Source and licensing

- Primary dataset record: [Mendeley Data, DOI 10.17632/mhb4zn3258.1](https://data.mendeley.com/datasets/mhb4zn3258/1)
- Related data article: [Data in Brief, DOI 10.1016/j.dib.2026.112484](https://doi.org/10.1016/j.dib.2026.112484)
- Machine-readable mirror: [Hugging Face dataset repository](https://huggingface.co/datasets/luisdavidtrejosrojas/cofinfad)

The Mendeley record states CC BY 4.0, while the Hugging Face mirror currently displays ODC-By. These notices are not identical. The project records both and does not redistribute the source CSV files until the applicable terms and attribution requirements have been reconciled. Downloading the files for local analysis does not mean this repository may republish them.

## Table design

The source is supplied as two CSV files:

| Table | Grain | Expected records | Join |
|---|---|---:|---|
| `customer_data.csv` | One row per customer | 48,723 | Primary key: `customer_id` |
| `transactions_data.csv` | One row per transaction event | 3,159,157 | Foreign key: `customer_id` |

The transaction table does not publish a dedicated transaction identifier. The pipeline must not invent a source transaction ID and present it as original. A deterministic row fingerprint may be added for technical deduplication only, with that distinction documented.

## Target-label and modelling policy

The published customer schema includes a `churn_probability` variable, but the data dictionary describes it as a probability/derived indicator. It is not, by itself, proof of a directly observed churn outcome. The first data-foundation release therefore:

1. Profiles and validates the field without treating it as the supervised target.
2. Keeps source-provided probabilities separate from any model-generated scores.
3. Does not train or report supervised churn metrics until a documented observed outcome and prediction horizon are verified.
4. Builds descriptive customer, transaction, engagement, product and risk-proxy analysis first.
5. Records whether any feature is derived, source-provided, or computed by this project to prevent target leakage.

If the source article's 30-day churn indicator can be traced to a documented outcome definition and observation window, that evidence must be added before it is approved as a target.

## Storage layout

Raw source files are downloaded locally and are intentionally excluded from Git:

```text
data/
  raw/
    cofinfad/
      customer_data.csv
      transactions_data.csv
  interim/
  processed/
  reports/
```

The intended analytical storage format is Parquet, partitioned by transaction date where useful. DuckDB will provide SQL analytics over Parquet without requiring the full transaction table to be loaded into Streamlit memory. CSV remains the source interchange format.

## Reproducible setup

From the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/download_cofinfad.py
python scripts/validate_cofinfad.py
```

The downloader verifies SHA-256 checksums published by the Hugging Face file pages. The validator writes a machine-readable report to `data/reports/cofinfad_validation.json`. A failed check must be investigated rather than bypassed.

## Acceptance gates

- Both source files exist and match their published SHA-256 checksums.
- Customer IDs are unique and non-null.
- Transaction customer IDs resolve to the customer table, with unmatched IDs reported.
- Row counts, date coverage, amount distributions, categories and missingness are reported.
- The customer and transaction tables remain separate at source grain.
- Currency remains COP throughout source-level analytics.
- No synthetic rows are added to inflate the source population.
- No supervised churn claim is made without an auditable target definition.
- Source attribution and licensing notes are displayed in the application and project documentation.

## Source references

Muñoz Guerrero, L. E., Ceballos, Y. F., & Trejos Rojas, L. D. *A comprehensive dataset of customer behavior in Latin American Fintech: 12-month transactional and demographic data for churn analysis*. Data in Brief, 65 (2026), 112484. https://doi.org/10.1016/j.dib.2026.112484

Muñoz Guerrero, L. E., Ceballos, Y. F., & Trejos Rojas, L. D. *COFINFAD: Colombian Fintech Financial Analytics Dataset* [Data set]. Mendeley Data. https://doi.org/10.17632/mhb4zn3258.1
