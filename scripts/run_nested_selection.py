"""Nested scalar selection under the inner-split protocol.

KDE, Hopkins, medoids, and synthesis use inner training rows only.
One scalar default is chosen by inner validation MAE, then the outer test
fold is scored. Superconduct and California are marked incomplete unless
--include-large is set.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loaders import load_dataset  # noqa: E402
from protocol import quantile_bins, reported_mae, run_outer_fold  # noqa: E402

SMALL = ("BodyFat", "Forest", "AutoMPG", "Debutanizer", "Energy", "SocMob")
LARGE = ("Superconduct", "California")
K_GRID = (8, 10, 12)
BW_GRID = (0.75, 1.0, 1.25)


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


def _bw_method(multiplier):
    if abs(float(multiplier) - 1.0) < 1e-12:
        return "silverman"

    def _scaled(kde):
        return float(multiplier) * kde.silverman_factor()

    return _scaled


def _val_mae(result):
    return float(result["val_mae_minmax"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hopkins-cut", default="tables")
    parser.add_argument("--include-large", action="store_true")
    parser.add_argument(
        "--out",
        default=str(ROOT / "results" / "nested_selection.csv"),
    )
    args = parser.parse_args()
    datasets = list(SMALL) + (list(LARGE) if args.include_large else [])
    rows = []
    for name in datasets:
        X, y, feature_names, schema = load_dataset(name)
        row_index = np.arange(len(y))
        for rep in range(5):
            splits = _outer_splits(X, y, seed=1000 + rep)
            for fold_id, (tr, te) in enumerate(splits):
                seed = 1000 * rep + fold_id
                k_scores = []
                k_results = {}
                for k in K_GRID:
                    result = run_outer_fold(
                        X[tr],
                        y[tr],
                        X[te],
                        y[te],
                        row_index[tr],
                        row_index[te],
                        feature_names,
                        schema,
                        seed=seed,
                        hopkins_cut=args.hopkins_cut,
                        n_prototypes=k,
                    )
                    k_results[k] = result
                    k_scores.append(( _val_mae(result), k))
                    print(
                        f"{name} K={k} rep={rep} fold={fold_id} "
                        f"val={_val_mae(result):.4f}",
                        flush=True,
                    )
                k_scores.sort()
                chosen_k = k_scores[0][1]
                chosen = k_results[chosen_k]
                report = reported_mae(chosen, schema)
                rows.append(
                    {
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "scalar": "n_prototypes",
                        "grid": "8|10|12",
                        "selected": chosen_k,
                        "inner_val_mae_minmax": f"{_val_mae(chosen):.8f}",
                        "mae_original": f"{chosen['mae_original']:.8f}",
                        "mae_transformed": f"{chosen['mae_transformed']:.8f}",
                        "report_scale": report["report_scale"],
                        "inner_train_only": "true",
                        "status": "MEASURED",
                    }
                )

                bw_scores = []
                bw_results = {}
                for mult in BW_GRID:
                    result = run_outer_fold(
                        X[tr],
                        y[tr],
                        X[te],
                        y[te],
                        row_index[tr],
                        row_index[te],
                        feature_names,
                        schema,
                        seed=seed,
                        hopkins_cut=args.hopkins_cut,
                        n_prototypes=10,
                        bw_method=_bw_method(mult),
                    )
                    bw_results[mult] = result
                    bw_scores.append((_val_mae(result), mult))
                    print(
                        f"{name} bw={mult} rep={rep} fold={fold_id} "
                        f"val={_val_mae(result):.4f}",
                        flush=True,
                    )
                bw_scores.sort()
                chosen_bw = bw_scores[0][1]
                chosen_bw_res = bw_results[chosen_bw]
                report_bw = reported_mae(chosen_bw_res, schema)
                rows.append(
                    {
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "scalar": "kde_bandwidth_multiplier",
                        "grid": "0.75|1.0|1.25",
                        "selected": chosen_bw,
                        "inner_val_mae_minmax": f"{_val_mae(chosen_bw_res):.8f}",
                        "mae_original": f"{chosen_bw_res['mae_original']:.8f}",
                        "mae_transformed": f"{chosen_bw_res['mae_transformed']:.8f}",
                        "report_scale": report_bw["report_scale"],
                        "inner_train_only": "true",
                        "status": "MEASURED",
                    }
                )

    if not args.include_large:
        for name in LARGE:
            rows.append(
                {
                    "dataset": name,
                    "rep": "",
                    "fold": "",
                    "scalar": "n_prototypes",
                    "grid": "8|10|12",
                    "selected": "",
                    "inner_val_mae_minmax": "",
                    "mae_original": "",
                    "mae_transformed": "",
                    "report_scale": "",
                    "inner_train_only": "true",
                    "status": "INCOMPLETE",
                }
            )
            rows.append(
                {
                    "dataset": name,
                    "rep": "",
                    "fold": "",
                    "scalar": "kde_bandwidth_multiplier",
                    "grid": "0.75|1.0|1.25",
                    "selected": "",
                    "inner_val_mae_minmax": "",
                    "mae_original": "",
                    "mae_transformed": "",
                    "report_scale": "",
                    "inner_train_only": "true",
                    "status": "INCOMPLETE",
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "rep",
        "fold",
        "scalar",
        "grid",
        "selected",
        "inner_val_mae_minmax",
        "mae_original",
        "mae_transformed",
        "report_scale",
        "inner_train_only",
        "status",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out, "n", len(rows))


if __name__ == "__main__":
    main()
