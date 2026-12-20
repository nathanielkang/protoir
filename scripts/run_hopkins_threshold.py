"""Measure ProtoIR MAE when the Hopkins threshold moves.

This runner uses the leakage-controlled protocol: the inner validation
split is taken before scaling, KDE, Hopkins, medoids, and synthesis.
The MLP early-stops on that held-out split only.

Output is written to results/hopkins_threshold_folds_protocol.csv so a
later run cannot overwrite the earlier measured fold file.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loaders import load_dataset  # noqa: E402
from protocol import quantile_bins, run_outer_fold  # noqa: E402
from schema import PAPER_DATASETS, get_schema  # noqa: E402

DATA = ROOT / "datasets"
# Do not write the historical measured file.
OUT = ROOT / "results" / "hopkins_threshold_folds_protocol.csv"
MEASURED_LOCKED = ROOT / "results" / "hopkins_threshold_folds.csv"

DATASETS = [
    ("Forest", "forestFires_clean.csv", "Area"),
    ("BodyFat", "bodyfat.csv", "class"),
    ("AutoMPG", "auto_mpg.csv", "class"),
    ("Debutanizer", "debutanizer.csv", "target"),
    ("Superconduct", "superconduct.csv", "critical_temp"),
    ("California", "california_housing.csv", "target"),
    ("Energy", "energy.csv", "Y1"),
    ("SocMob", "socmob.csv", "counts_for_sons_current_occupation"),
]

THRESHOLDS = [0.60, 0.65, 0.70, 0.73, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]


def load_xy(
    filename: str,
    target: str,
    dataset_name: str | None = None,
    bodyfat_path: str = "anthropometric",
):
    """Load features and target through the schema loader when named.

    BodyFat defaults to the anthropometric path (d=13, Density excluded).
    """
    if dataset_name is not None:
        X, y, _, _ = load_dataset(dataset_name, bodyfat_path=bodyfat_path)
        return X, y
    # Generic numeric CSV fallback when dataset_name is not provided.
    path = DATA / filename
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [c for c in rows[0].keys() if c != target]
    x_rows, y_rows = [], []
    for row in rows:
        try:
            y = float(row[target])
            x = [float(row[c]) for c in names]
        except (TypeError, ValueError):
            continue
        if np.isnan(y) or any(np.isnan(v) for v in x):
            continue
        x_rows.append(x)
        y_rows.append(y)
    return np.asarray(x_rows, dtype=float), np.asarray(y_rows, dtype=float)


def mae_on_branch(X_tr, y_tr, X_te, y_te, idx_tr, idx_te, threshold, seed, schema, feature_names):
    fold = run_outer_fold(
        X_tr,
        y_tr,
        X_te,
        y_te,
        idx_tr,
        idx_te,
        feature_names,
        schema,
        seed=seed,
        hopkins_cut=threshold,
    )
    # Default report is original units after inverse min-max.
    # Forest also records the transformed-scale MAE.
    mae = fold["mae_transformed"] if schema.get("also_emit_transformed_mae") else fold["mae_original"]
    return float(mae), float(fold["hopkins"]), fold


def done_keys(path: Path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["dataset"], r["rep"], r["fold"]) for r in csv.DictReader(f)}


def _outer_splits(X, y, seed):
    bins = quantile_bins(y, n_bins=5)
    try:
        from sklearn.model_selection import StratifiedKFold

        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return list(splitter.split(X, bins))
    except ValueError:
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
        return list(splitter.split(X))


def run(bodyfat_path: str = "anthropometric"):
    if OUT.resolve() == MEASURED_LOCKED.resolve():
        raise RuntimeError("Refusing to write the locked measured Hopkins CSV.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new_file = not OUT.exists()
    seen = done_keys(OUT)
    with OUT.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "rep",
                "fold",
                "hopkins",
                "mae_proto",
                "mae_noise",
                "mae_proto_original",
                "mae_noise_original",
                "report_scale",
            ],
        )
        if new_file:
            writer.writeheader()
        for name in PAPER_DATASETS:
            path_flag = bodyfat_path if name == "BodyFat" else "anthropometric"
            schema = get_schema(name, bodyfat_path=path_flag)
            X, y, feature_names, schema = load_dataset(name, bodyfat_path=path_flag)
            row_index = np.arange(len(y))
            for rep in range(5):
                splits = _outer_splits(X, y, seed=1000 + rep)
                for fold, (tr, te) in enumerate(splits):
                    key = (name, str(rep), str(fold))
                    if key in seen:
                        continue
                    seed = 1000 * rep + fold
                    t0 = time.time()
                    mae_p, hop, fold_p = mae_on_branch(
                        X[tr], y[tr], X[te], y[te], row_index[tr], row_index[te],
                        0.0, seed, schema, feature_names,
                    )
                    mae_n, _, fold_n = mae_on_branch(
                        X[tr], y[tr], X[te], y[te], row_index[tr], row_index[te],
                        1.1, seed, schema, feature_names,
                    )
                    writer.writerow({
                        "dataset": name,
                        "rep": rep,
                        "fold": fold,
                        "hopkins": f"{hop:.4f}",
                        "mae_proto": f"{mae_p:.6f}",
                        "mae_noise": f"{mae_n:.6f}",
                        "mae_proto_original": f"{fold_p['mae_original']:.6f}",
                        "mae_noise_original": f"{fold_n['mae_original']:.6f}",
                        "report_scale": schema.get("report_scale", "original"),
                    })
                    f.flush()
                    print(
                        f"{name} rep{rep} fold{fold} H={hop:.3f} "
                        f"proto={mae_p:.4f} noise={mae_n:.4f} {time.time()-t0:.1f}s",
                        flush=True,
                    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Measure ProtoIR MAE across Hopkins thresholds under the inner-split protocol."
    )
    parser.add_argument(
        "--bodyfat-path",
        default="anthropometric",
        choices=("anthropometric", "with_density", "printed"),
        help="anthropometric (d=13, Density excluded, default) or with_density (d=14)",
    )
    args = parser.parse_args()
    run(bodyfat_path=args.bodyfat_path)
