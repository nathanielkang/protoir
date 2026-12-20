"""Baseline dumps under the same outer splits and inner-split order as ProtoIR.

Writes OOF predictions and fold metrics. Does not overwrite
results/hopkins_threshold_folds.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines import augment_xy, train_downstream  # noqa: E402
from loaders import load_dataset  # noqa: E402
from protocol import inner_validation_split, quantile_bins, region_indicators  # noqa: E402
from protoir import ProtoIR, hopkins_cut_value  # noqa: E402
from schema import PAPER_DATASETS, snap_feature_matrix  # noqa: E402

LOCKED = ROOT / "results" / "hopkins_threshold_folds.csv"

DATA_LEVEL = (
    "vanilla",
    "pure_smoter",
    "smoter",
    "smogn",
    "calibrated_mixup",
)
LOSS_LEVEL = (
    "balanced_mse",
    "ranksim",
    "conr",
)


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


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def protoir_row_budget(X_inner, y_inner, seed, hopkins_cut):
    proto = ProtoIR(
        n_prototypes=10,
        hopkins_threshold=hopkins_cut_value(hopkins_cut),
        random_state=seed,
    )
    X_aug, y_aug = proto.fit_transform(X_inner, y_inner)
    return max(0, len(y_aug) - len(y_inner)), proto.branch_


def load_protoir_budgets(path):
    budgets = {}
    path = Path(path)
    if not path.is_file():
        return budgets
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["rep"]), int(row["fold"]))
            budgets[key] = int(float(row["n_synthetic"]))
    return budgets


def run_method(method, hopkins_cut, bodyfat_path, datasets, out_dir, protoir_metrics=None):
    oof_rows = []
    metric_rows = []
    cannot = []
    cut_value = hopkins_cut_value(hopkins_cut)
    budgets = load_protoir_budgets(protoir_metrics) if protoir_metrics else {}
    for name in datasets:
        path_flag = bodyfat_path if name == "BodyFat" else "anthropometric"
        X, y, feature_names, schema = load_dataset(name, bodyfat_path=path_flag)
        row_index = np.arange(len(y))
        for rep in range(5):
            splits = _outer_splits(X, y, seed=1000 + rep)
            for fold_id, (tr, te) in enumerate(splits):
                seed = 1000 * rep + fold_id
                split = inner_validation_split(X[tr], y[tr], row_index[tr], seed=seed)
                scaler_x = StandardScaler().fit(split["X_inner"])
                scaler_y = MinMaxScaler().fit(split["y_inner"].reshape(-1, 1))
                X_inner = scaler_x.transform(split["X_inner"])
                X_val = scaler_x.transform(split["X_val"])
                X_te = scaler_x.transform(X[te])
                y_inner = scaler_y.transform(split["y_inner"].reshape(-1, 1)).ravel()
                y_val = scaler_y.transform(split["y_val"].reshape(-1, 1)).ravel()
                y_te_minmax = scaler_y.transform(y[te].reshape(-1, 1)).ravel()

                cached = budgets.get((name, rep, fold_id))
                if cached is None:
                    n_syn_budget, _branch = protoir_row_budget(
                        X_inner, y_inner, seed, hopkins_cut
                    )
                else:
                    n_syn_budget = cached
                method_key = method.lower()
                try:
                    if method_key in LOSS_LEVEL:
                        X_aug, y_aug = X_inner, y_inner
                        n_syn = 0
                    else:
                        X_syn, y_syn = augment_xy(
                            method_key, X_inner, y_inner, n_syn_budget, seed
                        )
                        if schema.get("snap") and len(X_syn):
                            X_orig = scaler_x.inverse_transform(X_syn)
                            X_snap = snap_feature_matrix(X_orig, feature_names, schema)
                            X_syn = scaler_x.transform(X_snap)
                        if len(X_syn):
                            X_aug = np.vstack([X_inner, X_syn])
                            y_aug = np.concatenate([y_inner, y_syn])
                        else:
                            X_aug, y_aug = X_inner, y_inner
                        n_syn = int(len(y_aug) - len(y_inner))
                    model, val_mae = train_downstream(
                        method_key, X_aug, y_aug, X_val, y_val, seed
                    )
                except Exception as exc:
                    cannot.append(
                        {
                            "method": method,
                            "dataset": name,
                            "rep": rep,
                            "fold": fold_id,
                            "status": "failed",
                            "note": str(exc),
                        }
                    )
                    continue

                pred_te_minmax = np.asarray(model.predict(X_te), dtype=float)
                pred_te = scaler_y.inverse_transform(pred_te_minmax.reshape(-1, 1)).ravel()
                mae_original = float(np.mean(np.abs(pred_te - y[te])))
                mae_transformed = float(np.mean(np.abs(pred_te_minmax - y_te_minmax)))
                report_scale = (
                    "transformed" if schema.get("also_emit_transformed_mae") else "original"
                )
                q25 = float(np.percentile(split["y_inner"], 25))
                q75 = float(np.percentile(split["y_inner"], 75))
                lower, upper, center = region_indicators(y[te], q25, q75)
                metric_rows.append(
                    {
                        "method": method,
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "hopkins_cut": cut_value,
                        "n_inner": int(len(y_inner)),
                        "n_val": int(len(y_val)),
                        "n_test": int(len(te)),
                        "n_synthetic": n_syn,
                        "mae_original": f"{mae_original:.8f}",
                        "mae_transformed": f"{mae_transformed:.8f}",
                        "report_scale": report_scale,
                        "val_mae_minmax": f"{float(val_mae):.8f}",
                    }
                )
                for i, row_id in enumerate(row_index[te]):
                    oof_rows.append(
                        {
                            "method": method,
                            "dataset": name,
                            "rep": rep,
                            "fold": fold_id,
                            "row_index": int(row_id),
                            "y_true": f"{y[te][i]:.10g}",
                            "y_pred": f"{pred_te[i]:.10g}",
                            "y_true_minmax": f"{y_te_minmax[i]:.10g}",
                            "y_pred_minmax": f"{pred_te_minmax[i]:.10g}",
                            "in_lower_25": int(lower[i]),
                            "in_upper_25": int(upper[i]),
                            "in_center_50": int(center[i]),
                            "report_scale": report_scale,
                            "hopkins_cut": cut_value,
                        }
                    )
                print(
                    f"{method} {name} rep={rep} fold={fold_id} "
                    f"mae_orig={mae_original:.4f} n_syn={n_syn}",
                    flush=True,
                )

    out_dir = Path(out_dir)
    _write_csv(
        out_dir / f"{method}_oof_predictions.csv",
        [
            "method",
            "dataset",
            "rep",
            "fold",
            "row_index",
            "y_true",
            "y_pred",
            "y_true_minmax",
            "y_pred_minmax",
            "in_lower_25",
            "in_upper_25",
            "in_center_50",
            "report_scale",
            "hopkins_cut",
        ],
        oof_rows,
    )
    _write_csv(
        out_dir / f"{method}_fold_metrics.csv",
        [
            "method",
            "dataset",
            "rep",
            "fold",
            "hopkins_cut",
            "n_inner",
            "n_val",
            "n_test",
            "n_synthetic",
            "mae_original",
            "mae_transformed",
            "report_scale",
            "val_mae_minmax",
        ],
        metric_rows,
    )
    if cannot:
        _write_csv(
            out_dir / f"{method}_failed_folds.csv",
            ["method", "dataset", "rep", "fold", "status", "note"],
            cannot,
        )
    manifest = {
        "method": method,
        "hopkins_cut": cut_value,
        "bodyfat_path": bodyfat_path,
        "n_oof": len(oof_rows),
        "n_metric": len(metric_rows),
        "n_cannot": len(cannot),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{method}_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods",
        default="vanilla,pure_smoter,calibrated_mixup,smoter,smogn,balanced_mse,ranksim,conr",
    )
    parser.add_argument("--hopkins-cut", default="tables")
    parser.add_argument("--bodyfat-path", default="anthropometric")
    parser.add_argument(
        "--datasets",
        default=",".join(PAPER_DATASETS),
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "results" / "paper_protocol_tables_baselines"),
    )
    parser.add_argument(
        "--protoir-metrics",
        default=str(ROOT / "results" / "paper_protocol_tables" / "fold_metrics.csv"),
        help="Optional ProtoIR fold metrics used only to reuse the synthetic-row budget",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    if out_dir.resolve() == LOCKED.parent.resolve():
        raise RuntimeError("Refusing to write baselines into the locked results root.")
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    for method in methods:
        print("===", method, flush=True)
        run_method(
            method,
            args.hopkins_cut,
            args.bodyfat_path,
            datasets,
            out_dir,
            protoir_metrics=args.protoir_metrics,
        )


if __name__ == "__main__":
    main()
