"""Join California K=10 medoid indices to original CSV rows.

Default input is the tracked table artifacts/california_k10_medoids.csv.
The California source file must match SHA-256
6220ff06b9c4af8873d8e94b64add4063b793cd1ce1f95ba44f55d652175f804.

A protocol dump of medoid_indices.csv can be joined instead with --medoids.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loaders import load_dataset  # noqa: E402

DATA = ROOT / "datasets" / "california_housing.csv"
TRACKED = ROOT / "artifacts" / "california_k10_medoids.csv"
EXPECTED_SHA256 = "6220ff06b9c4af8873d8e94b64add4063b793cd1ce1f95ba44f55d652175f804"
FOLD1_REP0_IDS = (18681, 18144, 11517)
FOLD1_REP0_CHECK = {
    18681: {"MedInc": 2.1719, "AveRooms": 28.6, "target": 4.2, "cluster_size": 63},
    18144: {"MedInc": 7.4729, "target": 4.316},
    11517: {"MedInc": 8.8281, "target": 4.616},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_index(item: dict) -> int:
    if item.get("row_index_0based") not in (None, ""):
        return int(item["row_index_0based"])
    if item.get("medoid_row_index") not in (None, ""):
        return int(item["medoid_row_index"])
    if item.get("row_index") not in (None, ""):
        return int(item["row_index"])
    raise KeyError("medoid row index column missing")


def _close(actual: float, expected: float, tol: float = 1e-6) -> bool:
    return abs(float(actual) - float(expected)) <= tol


def verify_source_and_fold1(rows: list[dict], checksum: str) -> None:
    if checksum != EXPECTED_SHA256:
        raise SystemExit(
            f"California SHA-256 mismatch: got {checksum}, expected {EXPECTED_SHA256}"
        )
    fold1 = [
        row
        for row in rows
        if str(row.get("rep")) == "0" and str(row.get("fold")) == "1"
    ]
    ids = {_row_index(row) for row in fold1}
    missing = [idx for idx in FOLD1_REP0_IDS if idx not in ids]
    if missing:
        raise SystemExit(f"Rep0 Fold1 medoid IDs missing: {missing}")
    by_id = {_row_index(row): row for row in fold1}
    for idx, expect in FOLD1_REP0_CHECK.items():
        row = by_id[idx]
        for key, value in expect.items():
            if key not in row or row[key] in (None, ""):
                continue
            if not _close(row[key], value, tol=5e-4 if key != "cluster_size" else 0):
                raise SystemExit(
                    f"Rep0 Fold1 row {idx} {key}={row[key]} does not match {value}"
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--medoids",
        default=str(TRACKED if TRACKED.is_file() else ROOT / "results" / "paper_protocol_tables" / "medoid_indices.csv"),
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "results" / "california_medoid_provenance.csv"),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the California checksum and Rep0 Fold1 medoid IDs, then exit",
    )
    args = parser.parse_args()
    medoid_path = Path(args.medoids)
    if not medoid_path.is_file():
        raise SystemExit(f"Missing medoid table: {medoid_path}")
    if not DATA.is_file():
        raise SystemExit(f"Missing California table: {DATA}")

    X, y, feature_names, _schema = load_dataset("California")
    checksum = sha256_file(DATA)
    source_rows = []
    with medoid_path.open(newline="", encoding="utf-8") as f:
        source_rows = list(csv.DictReader(f))

    california_rows = []
    for item in source_rows:
        dataset = item.get("dataset")
        if dataset not in (None, "", "California"):
            continue
        california_rows.append(item)

    if not california_rows:
        raise SystemExit(f"No California medoid rows in {medoid_path}")

    # Tracked K=10 table already stores joined features; still re-join from the CSV.
    joined = []
    for item in california_rows:
        idx = _row_index(item)
        rec = {
            "row_index": idx,
            "fold": item.get("fold", ""),
            "rep": item.get("rep", ""),
            "prototype": item.get("prototype", ""),
            "target": f"{y[idx]:.10g}",
            "sha256": checksum,
        }
        if item.get("cluster_size") not in (None, ""):
            rec["cluster_size"] = item["cluster_size"]
        for j, name in enumerate(feature_names):
            rec[name] = f"{X[idx, j]:.10g}"
        joined.append(rec)

    verify_source_and_fold1(joined, checksum)
    print(
        "verified California SHA-256",
        checksum,
        "Rep0 Fold1 IDs",
        ",".join(str(i) for i in FOLD1_REP0_IDS),
    )
    if args.verify_only:
        return

    out = Path(args.out)
    fields = ["row_index", "fold", "rep", "prototype"] + list(feature_names) + [
        "target",
        "sha256",
    ]
    if any("cluster_size" in rec for rec in joined):
        fields.append("cluster_size")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(joined)
    print("wrote", out, "n", len(joined))


if __name__ == "__main__":
    main()
