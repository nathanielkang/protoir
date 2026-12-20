"""Measure Pure SMOTER and SMOGN feature-box exit on inner-training ranges.

Pure SMOTER is convex interpolation of rare rows (live alias: baselines.smoter).
SMOGN interpolates when the neighbour is close and otherwise adds Gaussian
jitter at 0.05 times the rare-set standard deviation.

The synthetic budget matches ProtoIR on the same inner-training split.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines import pure_convex_smoter, smogn  # noqa: E402
from loaders import load_dataset  # noqa: E402
from protoir import ProtoIR  # noqa: E402
from protocol import inner_validation_split, quantile_bins  # noqa: E402
from schema import PAPER_DATASETS  # noqa: E402

OUT = ROOT / "results" / "pure_smoter_box_exit.csv"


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


def _n_exit(X_syn, scaler, X_inner):
    if len(X_syn) == 0:
        return 0
    X_orig = scaler.inverse_transform(X_syn)
    lo = X_inner.min(axis=0)
    hi = X_inner.max(axis=0)
    outside = (X_orig < lo - 1e-12) | (X_orig > hi + 1e-12)
    return int(np.sum(np.any(outside, axis=1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="California")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    names = PAPER_DATASETS if args.datasets == "all" else tuple(
        item.strip() for item in args.datasets.split(",") if item.strip()
    )

    rows = []
    for name in names:
        X, y, _names, _schema = load_dataset(name)
        row_index = np.arange(len(y))
        for rep in range(args.reps):
            splits = _outer_splits(X, y, seed=1000 + rep)
            for fold_id, (tr, _te) in enumerate(splits):
                seed = 1000 * rep + fold_id
                split = inner_validation_split(X[tr], y[tr], row_index[tr], seed=seed)
                scaler = StandardScaler().fit(split["X_inner"])
                X_inner_std = scaler.transform(split["X_inner"])
                proto = ProtoIR(random_state=seed)
                X_aug, _y_aug = proto.fit_transform(split["X_inner"], split["y_inner"])
                n_syn = int(len(X_aug) - len(split["y_inner"]))
                X_pure, _ = pure_convex_smoter(
                    X_inner_std, split["y_inner"], n_syn, seed=seed
                )
                X_smogn, _ = smogn(X_inner_std, split["y_inner"], n_syn, seed=seed)
                n_pure = _n_exit(X_pure, scaler, split["X_inner"])
                n_smogn = _n_exit(X_smogn, scaler, split["X_inner"])
                rows.append(
                    {
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "n_synthetic": n_syn,
                        "pure_smoter_rows_outside_inner_box": n_pure,
                        "smogn_rows_outside_inner_box": n_smogn,
                        "pure_smoter_row_exit_rate": ""
                        if n_syn == 0
                        else f"{n_pure / n_syn:.8f}",
                        "smogn_row_exit_rate": ""
                        if n_syn == 0
                        else f"{n_smogn / n_syn:.8f}",
                        "note": "box is the inner-training feature range; SMOGN jitter scale 0.05",
                    }
                )
                print(
                    f"{name} rep={rep} fold={fold_id} n_syn={n_syn} "
                    f"pure_exit={n_pure} smogn_exit={n_smogn}",
                    flush=True,
                )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "rep",
        "fold",
        "n_synthetic",
        "pure_smoter_rows_outside_inner_box",
        "smogn_rows_outside_inner_box",
        "pure_smoter_row_exit_rate",
        "smogn_row_exit_rate",
        "note",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out, "n", len(rows))


if __name__ == "__main__":
    main()
