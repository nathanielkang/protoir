"""Summarize fold-mean MAE from a paper-protocol dump. Does not invent cells."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    path = Path(args.metrics)
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["dataset"]].append(row)
    out_rows = []
    for dataset, rows in groups.items():
        orig = [float(r["mae_original"]) for r in rows]
        tf = [float(r["mae_transformed"]) for r in rows]
        out_rows.append(
            {
                "dataset": dataset,
                "n_folds": len(rows),
                "fold_mean_mae_original": f"{sum(orig) / len(orig):.8f}",
                "fold_mean_mae_transformed": f"{sum(tf) / len(tf):.8f}",
            }
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "n_folds",
        "fold_mean_mae_original",
        "fold_mean_mae_transformed",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print("wrote", out, "n", len(out_rows))


if __name__ == "__main__":
    main()
