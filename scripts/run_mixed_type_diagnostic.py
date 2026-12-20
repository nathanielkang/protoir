"""Mixed-type k-medoids diagnostic on coded benchmarks.

Keeps the numeric-coding path as the default table path.
This runner writes a diagnostic CSV.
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
from schema import mixed_type_mask  # noqa: E402

MIXED_DATASETS = ("Forest", "AutoMPG", "Energy", "SocMob")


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hopkins-cut", default="tables")
    parser.add_argument(
        "--out",
        default=str(ROOT / "results" / "mixed_type_diagnostic.csv"),
    )
    args = parser.parse_args()
    rows = []
    for name in MIXED_DATASETS:
        X, y, feature_names, schema = load_dataset(name)
        mask = mixed_type_mask(feature_names, schema)
        row_index = np.arange(len(y))
        for metric in ("numeric", "gower"):
            for rep in range(5):
                splits = _outer_splits(X, y, seed=1000 + rep)
                for fold_id, (tr, te) in enumerate(splits):
                    seed = 1000 * rep + fold_id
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
                        feature_metric=metric,
                        categorical_mask=mask if metric == "gower" else None,
                    )
                    report = reported_mae(result, schema)
                    rows.append(
                        {
                            "dataset": name,
                            "feature_metric": metric,
                            "rep": rep,
                            "fold": fold_id,
                            "n_coded": int(np.sum(mask)),
                            "hopkins": f"{result['hopkins']:.6f}",
                            "branch": result["branch"],
                            "mae_original": f"{result['mae_original']:.8f}",
                            "mae_transformed": f"{result['mae_transformed']:.8f}",
                            "report_scale": report["report_scale"],
                                "note": (
                                "historical numeric-coding path"
                                if metric == "numeric"
                                else "Gower-style mixed-type diagnostic"
                            ),
                        }
                    )
                    print(
                        f"{name} {metric} rep={rep} fold={fold_id} "
                        f"mae={result['mae_original']:.4f}",
                        flush=True,
                    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "feature_metric",
        "rep",
        "fold",
        "n_coded",
        "hopkins",
        "branch",
        "mae_original",
        "mae_transformed",
        "report_scale",
        "note",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", out, "n", len(rows))


if __name__ == "__main__":
    main()
