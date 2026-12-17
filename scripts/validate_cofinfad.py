"""Profile and validate the downloaded COFINFAD customer and transaction tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "raw" / "cofinfad"
REPORT_DIR = ROOT / "data" / "reports"

CUSTOMER_FILE = SOURCE_DIR / "customer_data.csv"
TRANSACTION_FILE = SOURCE_DIR / "transactions_data.csv"

EXPECTED_CUSTOMERS = 48_723
EXPECTED_TRANSACTIONS = 3_159_157
EXPECTED_CUSTOMER_COLUMNS = 54
EXPECTED_TRANSACTION_COLUMNS = 4

REQUIRED_CUSTOMER_COLUMNS = {
    "customer_id", "age", "gender", "location", "customer_segment",
    "churn_probability", "customer_lifetime_value",
}
REQUIRED_TRANSACTION_COLUMNS = {"customer_id", "date", "amount", "type"}


def fail(message: str, errors: list[str]) -> None:
    errors.append(message)


def main() -> int:
    errors: list[str] = []
    report: dict = {
        "source": "COFINFAD",
        "source_doi": "10.17632/mhb4zn3258.1",
        "customer_file": str(CUSTOMER_FILE.relative_to(ROOT)),
        "transaction_file": str(TRANSACTION_FILE.relative_to(ROOT)),
        "checks": {},
    }

    for path in (CUSTOMER_FILE, TRANSACTION_FILE):
        if not path.exists():
            fail(f"Missing source file: {path}", errors)

    if errors:
        report["errors"] = errors
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (REPORT_DIR / "cofinfad_validation.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        return 1

    print("Reading customer table ...")
    customers = pd.read_csv(CUSTOMER_FILE, low_memory=False)
    print("Reading transaction table ...")
    transactions = pd.read_csv(TRANSACTION_FILE, low_memory=False)

    report["customers"] = {
        "rows": int(len(customers)),
        "columns": int(len(customers.columns)),
        "duplicate_customer_ids": int(customers["customer_id"].duplicated().sum())
        if "customer_id" in customers else None,
        "null_customer_ids": int(customers["customer_id"].isna().sum())
        if "customer_id" in customers else None,
        "missing_by_column": {
            key: int(value)
            for key, value in customers.isna().sum().items()
            if value
        },
    }
    report["transactions"] = {
        "rows": int(len(transactions)),
        "columns": int(len(transactions.columns)),
        "missing_by_column": {
            key: int(value)
            for key, value in transactions.isna().sum().items()
            if value
        },
    }

    missing_customer_columns = sorted(REQUIRED_CUSTOMER_COLUMNS - set(customers.columns))
    missing_transaction_columns = sorted(REQUIRED_TRANSACTION_COLUMNS - set(transactions.columns))
    if missing_customer_columns:
        fail(f"Customer table missing required columns: {missing_customer_columns}", errors)
    if missing_transaction_columns:
        fail(f"Transaction table missing required columns: {missing_transaction_columns}", errors)

    report["checks"]["customer_row_count_matches_published"] = len(customers) == EXPECTED_CUSTOMERS
    report["checks"]["transaction_row_count_matches_published"] = len(transactions) == EXPECTED_TRANSACTIONS
    report["checks"]["customer_column_count_matches_published"] = len(customers.columns) == EXPECTED_CUSTOMER_COLUMNS
    report["checks"]["transaction_column_count_matches_published"] = len(transactions.columns) == EXPECTED_TRANSACTION_COLUMNS

    if "customer_id" in customers:
        if customers["customer_id"].isna().any():
            fail("Customer table contains null customer_id values.", errors)
        if customers["customer_id"].duplicated().any():
            fail("Customer table customer_id is not unique.", errors)

    if REQUIRED_TRANSACTION_COLUMNS.issubset(transactions.columns):
        transactions["date"] = pd.to_datetime(transactions["date"], errors="coerce")
        transactions["amount"] = pd.to_numeric(transactions["amount"], errors="coerce")
        report["transactions"]["date_min"] = (
            transactions["date"].min().isoformat()
            if transactions["date"].notna().any() else None
        )
        report["transactions"]["date_max"] = (
            transactions["date"].max().isoformat()
            if transactions["date"].notna().any() else None
        )
        report["transactions"]["invalid_dates"] = int(transactions["date"].isna().sum())
        report["transactions"]["invalid_amounts"] = int(transactions["amount"].isna().sum())
        report["transactions"]["negative_amounts"] = int((transactions["amount"] < 0).sum())
        report["transactions"]["amount_quantiles"] = {
            str(q): float(transactions["amount"].quantile(q))
            for q in (0, 0.25, 0.5, 0.75, 0.95, 0.99, 1)
            if transactions["amount"].notna().any()
        }
        report["transactions"]["transaction_types"] = {
            str(key): int(value)
            for key, value in transactions["type"].value_counts(dropna=False).items()
        }

        if transactions["date"].isna().any():
            fail("Transaction table contains unparseable dates.", errors)
        if transactions["amount"].isna().any():
            fail("Transaction table contains non-numeric or missing amounts.", errors)

    if {"customer_id"}.issubset(customers.columns) and {"customer_id"}.issubset(transactions.columns):
        customer_ids = set(customers["customer_id"].dropna().unique())
        transaction_ids = set(transactions["customer_id"].dropna().unique())
        unmatched = transaction_ids - customer_ids
        report["referential_integrity"] = {
            "distinct_transaction_customer_ids": len(transaction_ids),
            "unmatched_distinct_customer_ids": len(unmatched),
            "unmatched_transaction_rows": int(
                transactions["customer_id"].isin(unmatched).sum()
            ),
        }
        if unmatched:
            fail(
                f"{len(unmatched):,} distinct transaction customer IDs do not match "
                "the customer table.",
                errors,
            )

    # Treat the provided churn score as a derived source field, never as a
    # validated observed target. Report only its availability and distribution.
    if "churn_probability" in customers:
        churn_score = pd.to_numeric(customers["churn_probability"], errors="coerce")
        report["source_churn_probability"] = {
            "non_null": int(churn_score.notna().sum()),
            "null": int(churn_score.isna().sum()),
            "minimum": float(churn_score.min()) if churn_score.notna().any() else None,
            "median": float(churn_score.median()) if churn_score.notna().any() else None,
            "maximum": float(churn_score.max()) if churn_score.notna().any() else None,
            "approved_as_observed_target": False,
        }

    report["errors"] = errors
    report["status"] = "passed" if not errors else "failed"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / "cofinfad_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nValidation report saved to {output}")

    # Count mismatches are warnings: published totals may be revised. Schema,
    # key, referential-integrity and parse failures are blocking errors.
    count_checks = [
        "customer_row_count_matches_published",
        "transaction_row_count_matches_published",
        "customer_column_count_matches_published",
        "transaction_column_count_matches_published",
    ]
    mismatches = [key for key in count_checks if not report["checks"].get(key, False)]
    if mismatches:
        print(f"WARNING: Published count/schema differences: {mismatches}")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
