from pathlib import Path
import hashlib

from scripts.download_cofinfad import FILES, sha256_file
from scripts.validate_cofinfad import (
    EXPECTED_CUSTOMERS,
    EXPECTED_TRANSACTIONS,
    REQUIRED_CUSTOMER_COLUMNS,
    REQUIRED_TRANSACTION_COLUMNS,
)


def test_source_files_have_published_sha256_checksums():
    assert set(FILES) == {"customer_data.csv", "transactions_data.csv"}
    for metadata in FILES.values():
        assert len(metadata["sha256"]) == 64
        int(metadata["sha256"], 16)
        assert metadata["url"].startswith("https://huggingface.co/datasets/")


def test_published_dataset_scale_and_table_contract():
    assert EXPECTED_CUSTOMERS == 48_723
    assert EXPECTED_TRANSACTIONS == 3_159_157
    assert {"customer_id", "churn_probability"} <= REQUIRED_CUSTOMER_COLUMNS
    assert {"customer_id", "date", "amount", "type"} == REQUIRED_TRANSACTION_COLUMNS


def test_sha256_file(tmp_path: Path):
    payload = b"cofinfad integrity check"
    file_path = tmp_path / "sample.bin"
    file_path.write_bytes(payload)
    assert sha256_file(file_path) == hashlib.sha256(payload).hexdigest()
