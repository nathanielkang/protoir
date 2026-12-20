"""California box-exit diagnostic with 100 synthetic rows per fold.

The diagnostic draws 100 synthetic rows on each of the five outer folds of
repetition 0. That count is independent of the training augmentation budget.

Inner-training features are standardized, synthetic rows are generated, and
the rows are restored to original units before the coordinate min-max box
test. The box is the inner-training minimum and maximum of the original
features.

Pure SMOTER interpolates rare rows with one convex weight.
Live SMOGN interpolates when the neighbour is close and otherwise adds
unclipped Gaussian jitter at 0.05 times the rare-set standard deviation.
A separate named path applies unclipped Gaussian jitter at 0.13 times the
standardized inner-training feature standard deviation after convex
interpolation. That 0.13 path is not SMOTE-R.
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
from protocol import inner_validation_split, quantile_bins  # noqa: E402

OUT = ROOT / "results" / "pure_smoter_box_exit.csv"
N_SYN = 100
JITTER_013 = 0.13


def _outer_splits(X, y, seed):
    bins = quantile_bins(y, n_bins=5)
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(X, bins))


def _n_exit(X_syn, lo, hi, tol=1e-12):
    if len(X_syn) == 0:
        return 0
    outside = (X_syn < lo - tol) | (X_syn > hi + tol)
    return int(np.sum(np.any(outside, axis=1)))


def _post_interp_jitter_013(X_std, y_inner, n_syn, seed):
    X_pure, y_pure = pure_convex_smoter(X_std, y_inner, n_syn, seed=seed)
    rng = np.random.default_rng(seed + 17)
    feat_std = np.std(X_std, axis=0)
    X_jit = X_pure + rng.normal(0.0, 1.0, size=X_pure.shape) * (JITTER_013 * feat_std)
    return X_jit, y_pure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    X, y, _names, _schema = load_dataset("California")
    row_index = np.arange(len(y))
    splits = _outer_splits(X, y, seed=1000)
    rows = []
    for fold_id, (tr, _te) in enumerate(splits):
        seed = fold_id
        split = inner_validation_split(X[tr], y[tr], row_index[tr], seed=seed)
        X_inner = split["X_inner"]
        y_inner = split["y_inner"]
        scaler = StandardScaler().fit(X_inner)
        X_std = scaler.transform(X_inner)
        lo = X_inner.min(axis=0)
        hi = X_inner.max(axis=0)
        X_pure, _ = pure_convex_smoter(X_std, y_inner, N_SYN, seed=seed)
        X_smogn, _ = smogn(X_std, y_inner, N_SYN, seed=seed)
        X_jit, _ = _post_interp_jitter_013(X_std, y_inner, N_SYN, seed)
        n_pure = _n_exit(scaler.inverse_transform(X_pure), lo, hi)
        n_smogn = _n_exit(scaler.inverse_transform(X_smogn), lo, hi)
        n_jit = _n_exit(scaler.inverse_transform(X_jit), lo, hi)
        rows.append(
            {
                "dataset": "California",
                "rep": 0,
                "fold": fold_id,
                "n_synthetic": N_SYN,
                "pure_smoter_rows_outside_inner_box": n_pure,
                "smogn_rows_outside_inner_box": n_smogn,
                "interp_then_jitter_0_13_rows_outside_inner_box": n_jit,
                "pure_smoter_row_exit_rate": f"{n_pure / N_SYN:.8f}",
                "smogn_row_exit_rate": f"{n_smogn / N_SYN:.8f}",
                "interp_then_jitter_0_13_row_exit_rate": f"{n_jit / N_SYN:.8f}",
                "note": (
                    "100 synthetic rows per fold; box is the inner-training "
                    "coordinate min-max of the original features; SMOGN jitter "
                    "0.05; post-interpolation unclipped Gaussian jitter 0.13"
                ),
            }
        )
        print(
            f"California fold={fold_id} n_syn={N_SYN} "
            f"pure_exit={n_pure} smogn_exit={n_smogn} jitter013_exit={n_jit}",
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
        "interp_then_jitter_0_13_rows_outside_inner_box",
        "pure_smoter_row_exit_rate",
        "smogn_row_exit_rate",
        "interp_then_jitter_0_13_row_exit_rate",
        "note",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out, "n", len(rows))


if __name__ == "__main__":
    main()
