"""Build a compact DuckDB + Parquet analytical foundation from validated COFINFAD CSVs.

Run after download and validation:
    python scripts/build_cofinfad_warehouse.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cofinfad"
OUT = ROOT / "data" / "processed" / "cofinfad"
REPORT = ROOT / "data" / "reports" / "cofinfad_warehouse.json"
DB_PATH = OUT / "cofinfad.duckdb"


def sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def run_validation() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_cofinfad.py")],
        cwd=ROOT,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "COFINFAD validation failed. Resolve the validation report before "
            "building analytical tables."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip the validation subprocess only when you have just validated unchanged files.",
    )
    args = parser.parse_args()

    customer_csv = RAW / "customer_data.csv"
    transaction_csv = RAW / "transactions_data.csv"
    for path in (customer_csv, transaction_csv):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run python scripts/download_cofinfad.py first."
            )

    if not args.skip_validation:
        run_validation()

    OUT.mkdir(parents=True, exist_ok=True)
    customer_parquet = OUT / "customers.parquet"
    transaction_partition_dir = OUT / "transactions"
    customer_features = OUT / "customer_transaction_features.parquet"

    if transaction_partition_dir.exists():
        for path in transaction_partition_dir.rglob("*"):
            if path.is_file():
                path.unlink()
        for path in sorted(transaction_partition_dir.rglob("*"), reverse=True):
            if path.is_dir():
                path.rmdir()
        transaction_partition_dir.rmdir()

    con = duckdb.connect(str(DB_PATH))
    try:
        customer_source = sql_path(customer_csv)
        transaction_source = sql_path(transaction_csv)
        customer_target = sql_path(customer_parquet)
        transaction_target = sql_path(transaction_partition_dir)
        feature_target = sql_path(customer_features)

        con.execute(
            f"""
            COPY (
                SELECT *
                FROM read_csv_auto('{customer_source}', header = true)
            )
            TO '{customer_target}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(customer_id AS BIGINT) AS customer_id,
                    CAST(date AS DATE) AS transaction_date,
                    CAST(amount AS DOUBLE) AS amount_cop,
                    CAST(type AS VARCHAR) AS transaction_type,
                    strftime(CAST(date AS DATE), '%Y-%m') AS transaction_month
                FROM read_csv_auto('{transaction_source}', header = true)
            )
            TO '{transaction_target}'
            (FORMAT PARQUET, PARTITION_BY (transaction_month), COMPRESSION ZSTD)
            """
        )

        transaction_glob = sql_path(transaction_partition_dir / "**" / "*.parquet")
        con.execute(
            f"""
            COPY (
                WITH txn AS (
                    SELECT
                        customer_id,
                        COUNT(*) AS transaction_count,
                        SUM(amount_cop) AS total_transaction_value_cop,
                        AVG(amount_cop) AS average_transaction_value_cop,
                        MEDIAN(amount_cop) AS median_transaction_value_cop,
                        MIN(transaction_date) AS first_transaction_date,
                        MAX(transaction_date) AS last_transaction_date,
                        COUNT(DISTINCT transaction_month) AS active_transaction_months,
                        COUNT(DISTINCT transaction_type) AS transaction_type_count,
                        SUM(CASE WHEN dayofweek(transaction_date) IN (0, 6)
                                 THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS weekend_transaction_ratio
                    FROM read_parquet('{transaction_glob}', hive_partitioning = true)
                    GROUP BY customer_id
                )
                SELECT
                    c.customer_id,
                    COALESCE(t.transaction_count, 0) AS transaction_count,
                    COALESCE(t.total_transaction_value_cop, 0) AS total_transaction_value_cop,
                    t.average_transaction_value_cop,
                    t.median_transaction_value_cop,
                    t.first_transaction_date,
                    t.last_transaction_date,
                    COALESCE(t.active_transaction_months, 0) AS active_transaction_months,
                    COALESCE(t.transaction_type_count, 0) AS transaction_type_count,
                    t.weekend_transaction_ratio
                FROM read_parquet('{customer_target}') c
                LEFT JOIN txn t USING (customer_id)
            )
            TO '{feature_target}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        customer_count = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{customer_target}')"
        ).fetchone()[0]
        transaction_count = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{transaction_glob}', hive_partitioning = true)"
        ).fetchone()[0]
        feature_count = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{feature_target}')"
        ).fetchone()[0]
        monthly = con.execute(
            f"""
            SELECT transaction_month, COUNT(*) AS transaction_count,
                   SUM(amount_cop) AS transaction_value_cop
            FROM read_parquet('{transaction_glob}', hive_partitioning = true)
            GROUP BY transaction_month ORDER BY transaction_month
            """
        ).fetchdf().to_dict(orient="records")

        result = {
            "status": "built",
            "source": "COFINFAD",
            "currency": "COP",
            "storage": "DuckDB catalog + ZSTD-compressed Parquet",
            "customer_rows": int(customer_count),
            "transaction_rows": int(transaction_count),
            "customer_feature_rows": int(feature_count),
            "paths": {
                "database": str(DB_PATH.relative_to(ROOT)),
                "customers": str(customer_parquet.relative_to(ROOT)),
                "transactions": str(transaction_partition_dir.relative_to(ROOT)),
                "customer_transaction_features": str(customer_features.relative_to(ROOT)),
            },
            "monthly_transaction_summary": monthly,
        }
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(json.dumps(result, indent=2, default=str))
        print(f"Warehouse report saved to {REPORT}")
    finally:
        con.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
