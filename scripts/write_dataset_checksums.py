"""Write SHA-256 checksums for the benchmark CSV files."""
from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUT = ROOT / "results" / "dataset_checksums.csv"

FILES = [
    ("Forest", "forestFires_clean.csv"),
    ("BodyFat", "bodyfat.csv"),
    ("AutoMPG", "auto_mpg.csv"),
    ("Debutanizer", "debutanizer.csv"),
    ("Superconduct", "superconduct.csv"),
    ("California", "california_housing.csv"),
    ("Energy", "energy.csv"),
    ("SocMob", "socmob.csv"),
    ("Ames_public_jse", "ames_housing.csv"),
    ("Yacht_uci_copy", "yacht.csv"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def n_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        return sum(1 for _ in reader)


def main():
    rows = []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for name, filename in FILES:
        path = DATA / filename
        if not path.is_file():
            rows.append(
                {
                    "dataset": name,
                    "file": filename,
                    "exists": "false",
                    "n_rows": "",
                    "n_bytes": "",
                    "sha256": "",
                    "status": "missing",
                    "written_utc": stamp,
                }
            )
            continue
        rows.append(
            {
                "dataset": name,
                "file": filename,
                "exists": "true",
                "n_rows": str(n_rows(path)),
                "n_bytes": str(path.stat().st_size),
                "sha256": sha256_file(path),
                "status": "MEASURED",
                "written_utc": stamp,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "file",
        "exists",
        "n_rows",
        "n_bytes",
        "sha256",
        "status",
        "written_utc",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
