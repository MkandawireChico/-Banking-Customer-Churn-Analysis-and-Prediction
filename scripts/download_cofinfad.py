"""Download the two COFINFAD source tables and verify published SHA-256 hashes.

The files are fetched from the dataset author's Hugging Face mirror. The
project's provenance document records the Mendeley DOI and a license notice
difference between the Mendeley record and the mirror. Do not redistribute
the downloaded files until the terms have been reconciled.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "raw" / "cofinfad"

FILES = {
    "customer_data.csv": {
        "url": "https://huggingface.co/datasets/luisdavidtrejosrojas/cofinfad/resolve/main/customer_data.csv",
        "sha256": "bb3865b68c247caaa28821238c3d9fa9c745ca8837c42f89b5d7e310beb98c8d",
        "expected_bytes": 23_500_000,
    },
    "transactions_data.csv": {
        "url": "https://huggingface.co/datasets/luisdavidtrejosrojas/cofinfad/resolve/main/transactions_data.csv",
        "sha256": "09fa21b8d74692cdcbfbf10ee58b55b00c874280a57aa926650e2fe55c60859ec",
        "expected_bytes": 119_000_000,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(name: str, metadata: dict, force: bool = False) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT_DIR / name
    if destination.exists() and not force:
        actual = sha256_file(destination)
        if actual == metadata["sha256"]:
            print(f"Verified existing file: {destination}")
            return destination
        raise RuntimeError(
            f"{destination} already exists but its SHA-256 does not match. "
            "Move it aside or rerun with --force."
        )

    request = Request(
        metadata["url"],
        headers={"User-Agent": "banking-customer-intelligence-data-pipeline/1.0"},
    )
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{name}.", suffix=".part", dir=OUTPUT_DIR
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        print(f"Downloading {name} ...")
        with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            total = response.headers.get("Content-Length")
            if total:
                print(f"Remote content length: {int(total):,} bytes")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)

        actual = sha256_file(temporary)
        if actual != metadata["sha256"]:
            raise RuntimeError(
                f"Checksum mismatch for {name}: expected "
                f"{metadata['sha256']}, received {actual}"
            )
        temporary.replace(destination)
        print(f"Saved and verified: {destination}")
        return destination
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing files after downloading and verifying new copies.",
    )
    args = parser.parse_args()

    try:
        for name, metadata in FILES.items():
            download_one(name, metadata, force=args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\nBoth COFINFAD source files downloaded and checksum-verified.")
    print("Next step: python scripts/validate_cofinfad.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
