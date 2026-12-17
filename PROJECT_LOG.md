# Project Log — Banking Customer Intelligence Platform

## 2026-12-17 — International data foundation scaffold

### Completed
- Confirmed the international dataset choice: COFINFAD.
- Inspected the existing repository and confirmed the current live Streamlit app still reads the earlier synthetic Malawi-focused cohort.
- Created the isolated branch `data/cofinfad-foundation` from `main`; production branch and deployment remain untouched.
- Added dataset provenance, source table grain, COP currency, licensing discrepancy and target-label policy in `docs/DATA_FOUNDATION.md`.
- Added a checksum-verifying source downloader.
- Added a data validator for schema, row counts, unique customer IDs, date/amount parsing, missingness and customer-to-transaction referential integrity.
- Added a DuckDB/Parquet warehouse builder for monthly transaction partitions and customer-level transaction aggregates.
- Added a source-contract test and added DuckDB to project dependencies.
- Updated `.gitignore` so raw CSVs, Parquet extracts and DuckDB files are not committed.
- Reframed README and added the project plan.

### Evidence and limitations
- The published source reports 48,723 customers and 3,159,157 transactions.
- The Mendeley record and Hugging Face mirror display different licence notices; the repository documents this and does not redistribute raw data.
- The dataset's published `churn_probability` field is not approved as a supervised ground-truth label.
- The source files have not yet been downloaded or validated in this environment because outbound network access from the local execution container was unavailable.
- No data-quality results, warehouse row counts, model metrics or new dashboard features are claimed yet.

### Next step
Download the two COFINFAD CSV files on the user's machine using `python scripts/download_cofinfad.py`, then run `python scripts/validate_cofinfad.py`. Review the generated report before building dashboard metrics or training any model.
