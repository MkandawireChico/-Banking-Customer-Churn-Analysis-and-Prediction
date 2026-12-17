# Banking Customer Intelligence Platform — Project Plan

## Objective

Upgrade the earlier synthetic-data churn dashboard into a substantial, reproducible international banking intelligence platform based on the published COFINFAD dataset. Preserve source geography, COP currency, source definitions and evidence. Do not inflate counts or imply the data represents Malawi.

## Primary source

COFINFAD, Colombian Fintech Financial Analytics Dataset.

- 48,723 published customer profiles
- 3,159,157 published transaction records
- 57 variables across two related tables
- 2023 observation period
- Colombian pesos (COP)

See [DATA_FOUNDATION.md](docs/DATA_FOUNDATION.md) for source links, provenance caveat and licensing discrepancy.

## Workstreams

1. **Data foundation** — source acquisition, checksums, schema validation, key integrity, quality profiling, data dictionary and source attribution.
2. **Analytical warehouse** — DuckDB and Parquet, monthly transaction partitions, customer-level transaction aggregates and reusable SQL views.
3. **Business intelligence** — executive portfolio view, transaction intelligence, customer 360, customer segmentation, product adoption and customer experience.
4. **Predictive analytics** — only validated targets; leakage review, temporal validation, calibration, explainability and subgroup evaluation.
5. **Application rebuild** — light desktop-first interface with clear navigation, drilldowns, filters, exports and evidence-backed metrics.
6. **Governance and delivery** — data lineage, quality reports, model cards, reproducibility, deployment and portfolio documentation.

## Current milestone: data foundation scaffold

- [x] Create isolated branch `data/cofinfad-foundation`.
- [x] Document dataset provenance, table grain, currency, licensing caveat and target-label policy.
- [x] Add checksum-verified downloader.
- [x] Add schema, key, date, amount and referential-integrity validator.
- [x] Add DuckDB/Parquet warehouse builder.
- [x] Keep raw and full analytical files out of Git.
- [x] Reframe README around the international project.
- [ ] Download both source files and verify their hashes locally.
- [ ] Run validation against the downloaded files and inspect all warnings.
- [ ] Build the warehouse and verify output row counts and monthly partitions.
- [ ] Review field definitions and data distributions before designing dashboard KPIs.

## Acceptance criteria

- No source data is silently relabelled, fabricated or mixed with the previous synthetic cohort.
- Source files match published checksums.
- Customer and transaction tables retain their native grain and are joined by the source customer key.
- Referential integrity and quality exceptions are measured and documented.
- All monetary analysis remains in COP.
- The source `churn_probability` field is not treated as observed churn ground truth without a documented target definition.
- Dashboard metrics reconcile to warehouse queries.
- The full transaction history is not loaded into Streamlit memory for every interaction.

## Delivery discipline

Each milestone must include code, tests or reproducible evidence, a concise project-log entry and an explicit next step. Avoid changing the production Streamlit deployment until the new data foundation has passed validation.
