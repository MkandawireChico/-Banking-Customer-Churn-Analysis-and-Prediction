# Data directory

The raw COFINFAD CSV files are not committed to this repository.

Run the following from the repository root to download and validate the source data:

```bash
python scripts/download_cofinfad.py
python scripts/validate_cofinfad.py
```

Expected local files:

- `data/raw/cofinfad/customer_data.csv`
- `data/raw/cofinfad/transactions_data.csv`

Validation output:

- `data/reports/cofinfad_validation.json`

See [the data foundation document](../docs/DATA_FOUNDATION.md) for source provenance, licensing caveats, data grain, target-label restrictions and acceptance criteria.

**Do not commit raw customer or transaction CSV files, processed full-population extracts, or personally identifying data.** The published source is described as anonymized; preserve its source identifiers only for analytical joins and do not attempt re-identification.
