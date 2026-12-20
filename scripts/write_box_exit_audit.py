"""Measure synthetic-row box exit against reconstructed inner-train ranges."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loaders import load_dataset  # noqa: E402
from protocol import inner_validation_split, quantile_bins  # noqa: E402
from schema import PAPER_DATASETS  # noqa: E402


def _outer_splits(X, y, seed):
    bins = quantile_bins(y, n_bins=5)
    try:
        from sklearn.model_selection import StratifiedKFold

        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return list(splitter.split(X, bins))
    except ValueError:
        from sklearn.model_selection import KFold

        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
        return list(splitter.split(X))


def _read_synth(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--synthetic",
        default=str(ROOT / "results" / "paper_protocol_tables" / "synthetic_rows.csv"),
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "results" / "box_exit_audit.csv"),
    )
    args = parser.parse_args()
    synth_path = Path(args.synthetic)
    if not synth_path.is_file():
        raise SystemExit(f"missing {synth_path}")
    synth_rows = _read_synth(synth_path)
    by_fold = {}
    for row in synth_rows:
        key = (row["dataset"], int(row["rep"]), int(row["fold"]))
        by_fold.setdefault(key, []).append(row)

    out_rows = []
    for name in PAPER_DATASETS:
        X, y, feature_names, _schema = load_dataset(name)
        row_index = np.arange(len(y))
        for rep in range(5):
            splits = _outer_splits(X, y, seed=1000 + rep)
            for fold_id, (tr, _te) in enumerate(splits):
                seed = 1000 * rep + fold_id
                split = inner_validation_split(X[tr], y[tr], row_index[tr], seed=seed)
                lo = split["X_inner"].min(axis=0)
                hi = split["X_inner"].max(axis=0)
                items = by_fold.get((name, rep, fold_id), [])
                n_syn = len(items)
                n_exit = 0
                n_feat_exit = 0
                for item in items:
                    feats = json.loads(item["features_json"])
                    vec = np.asarray([float(feats[n]) for n in feature_names], dtype=float)
                    outside = (vec < lo - 1e-12) | (vec > hi + 1e-12)
                    if np.any(outside):
                        n_exit += 1
                    n_feat_exit += int(np.sum(outside))
                out_rows.append(
                    {
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "n_synthetic": n_syn,
                        "n_rows_outside_inner_box": n_exit,
                        "row_exit_rate": "" if n_syn == 0 else f"{n_exit / n_syn:.8f}",
                        "n_feature_exits": n_feat_exit,
                        "note": "box is the inner-training feature range",
                    }
                )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "rep",
        "fold",
        "n_synthetic",
        "n_rows_outside_inner_box",
        "row_exit_rate",
        "n_feature_exits",
        "note",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print("wrote", out, "n", len(out_rows))


if __name__ == "__main__":
    main()
