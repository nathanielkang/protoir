"""Current-protocol Yacht and Ames dumps.

Yacht is scored at the calibrated Hopkins cut 0.73, including the mixed
branch if folds fall on both sides. Ames reports original USD MAE and
transformed min-max MAE.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines import augment_xy, train_downstream  # noqa: E402
from loaders import load_dataset, snap_ames_one_hot  # noqa: E402
from protocol import (  # noqa: E402
    inner_validation_split,
    quantile_bins,
    reported_mae,
    run_outer_fold,
    train_mlp_early_stop,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402

OUT = ROOT / "results" / "yacht_ames_protocol"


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


def _write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_yacht(hopkins_cut="calibrated"):
    X, y, feature_names, schema = load_dataset("Yacht")
    row_index = np.arange(len(y))
    metrics = []
    oof = []
    branches = []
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
                hopkins_cut=hopkins_cut,
            )
            report = reported_mae(result, schema)
            branches.append(result["branch"])
            metrics.append(
                {
                    "dataset": "Yacht",
                    "rep": rep,
                    "fold": fold_id,
                    "hopkins": f"{result['hopkins']:.6f}",
                    "hopkins_cut": result["hopkins_cut"],
                    "branch": result["branch"],
                    "mae_original": f"{result['mae_original']:.8f}",
                    "mae_transformed": f"{result['mae_transformed']:.8f}",
                    "report_scale": report["report_scale"],
                }
            )
            for i, row_id in enumerate(result["idx_test"]):
                oof.append(
                    {
                        "dataset": "Yacht",
                        "rep": rep,
                        "fold": fold_id,
                        "row_index": int(row_id),
                        "y_true": f"{result['y_test'][i]:.10g}",
                        "y_pred": f"{result['pred_test'][i]:.10g}",
                        "y_true_minmax": f"{result['y_test_minmax'][i]:.10g}",
                        "y_pred_minmax": f"{result['pred_test_minmax'][i]:.10g}",
                        "branch": result["branch"],
                        "hopkins": f"{result['hopkins']:.6f}",
                    }
                )
            print(
                f"Yacht rep={rep} fold={fold_id} H={result['hopkins']:.3f} "
                f"branch={result['branch']} mae={result['mae_original']:.4f}",
                flush=True,
            )
    mixed = len(set(branches)) > 1
    _write(
        OUT / "yacht_fold_metrics.csv",
        [
            "dataset",
            "rep",
            "fold",
            "hopkins",
            "hopkins_cut",
            "branch",
            "mae_original",
            "mae_transformed",
            "report_scale",
        ],
        metrics,
    )
    _write(
        OUT / "yacht_oof_predictions.csv",
        [
            "dataset",
            "rep",
            "fold",
            "row_index",
            "y_true",
            "y_pred",
            "y_true_minmax",
            "y_pred_minmax",
            "branch",
            "hopkins",
        ],
        oof,
    )
    summary = {
        "dataset": "Yacht",
        "hopkins_cut": hopkins_cut,
        "n_folds": len(metrics),
        "n_prototype": int(sum(b == "prototype" for b in branches)),
        "n_noise": int(sum(b == "noise" for b in branches)),
        "mixed_branch": mixed,
        "mean_mae_original": float(np.mean([float(r["mae_original"]) for r in metrics])),
    }
    (OUT / "yacht_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _ames_fold(X, y, tr, te, row_index, schema, seed, method):
    split = inner_validation_split(X[tr], y[tr], row_index[tr], seed=seed)
    scaler_x = StandardScaler().fit(split["X_inner"])
    scaler_y = MinMaxScaler().fit(split["y_inner"].reshape(-1, 1))
    X_inner = scaler_x.transform(split["X_inner"])
    X_val = scaler_x.transform(split["X_val"])
    X_te = scaler_x.transform(X[te])
    y_inner = scaler_y.transform(split["y_inner"].reshape(-1, 1)).ravel()
    y_val = scaler_y.transform(split["y_val"].reshape(-1, 1)).ravel()
    y_te_minmax = scaler_y.transform(y[te].reshape(-1, 1)).ravel()
    if method == "protoir":
        result = run_outer_fold(
            X[tr],
            y[tr],
            X[te],
            y[te],
            row_index[tr],
            row_index[te],
            list(schema["features"]),
            schema,
            seed=seed,
            hopkins_cut="tables",
        )
        # Re-snap one-hot blocks on the synthetic rows already inverted by the protocol.
        return result
    X_syn, y_syn = augment_xy(method, X_inner, y_inner, n_synthetic=0, seed=seed)
    if method == "calibrated_mixup":
        X_syn, y_syn = augment_xy(method, X_inner, y_inner, None, seed)
    if len(X_syn):
        X_orig = scaler_x.inverse_transform(X_syn)
        X_orig = snap_ames_one_hot(X_orig, schema)
        X_syn = scaler_x.transform(X_orig)
        X_aug = np.vstack([X_inner, X_syn])
        y_aug = np.concatenate([y_inner, y_syn])
    else:
        X_aug, y_aug = X_inner, y_inner
    model, val_mae = train_downstream(method, X_aug, y_aug, X_val, y_val, seed)
    pred_te_minmax = np.asarray(model.predict(X_te), dtype=float)
    pred_te = scaler_y.inverse_transform(pred_te_minmax.reshape(-1, 1)).ravel()
    return {
        "hopkins": "",
        "branch": method,
        "mae_original": float(np.mean(np.abs(pred_te - y[te]))),
        "mae_transformed": float(np.mean(np.abs(pred_te_minmax - y_te_minmax))),
        "idx_test": row_index[te],
        "y_test": y[te],
        "pred_test": pred_te,
        "y_test_minmax": y_te_minmax,
        "pred_test_minmax": pred_te_minmax,
        "val_mae_minmax": val_mae,
        "n_synthetic": int(len(y_aug) - len(y_inner)),
    }


def run_ames():
    X, y, feature_names, schema = load_dataset("Ames")
    row_index = np.arange(len(y))
    metrics = []
    oof = []
    for method in ("protoir", "calibrated_mixup"):
        for rep in range(5):
            splits = _outer_splits(X, y, seed=1000 + rep)
            for fold_id, (tr, te) in enumerate(splits):
                seed = 1000 * rep + fold_id
                if method == "protoir":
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
                        hopkins_cut="tables",
                    )
                else:
                    result = _ames_fold(X, y, tr, te, row_index, schema, seed, method)
                metrics.append(
                    {
                        "method": method,
                        "dataset": "Ames",
                        "rep": rep,
                        "fold": fold_id,
                        "d": schema["d"],
                        "n": len(y),
                        "hopkins": result.get("hopkins", ""),
                        "branch": result.get("branch", method),
                        "mae_original_usd": f"{result['mae_original']:.8f}",
                        "mae_transformed": f"{result['mae_transformed']:.8f}",
                        "note": "Ames original-unit MAE in USD",
                    }
                )
                for i, row_id in enumerate(result["idx_test"]):
                    oof.append(
                        {
                            "method": method,
                            "dataset": "Ames",
                            "rep": rep,
                            "fold": fold_id,
                            "row_index": int(row_id),
                            "y_true_usd": f"{result['y_test'][i]:.10g}",
                            "y_pred_usd": f"{result['pred_test'][i]:.10g}",
                            "y_true_minmax": f"{result['y_test_minmax'][i]:.10g}",
                            "y_pred_minmax": f"{result['pred_test_minmax'][i]:.10g}",
                        }
                    )
                print(
                    f"Ames {method} rep={rep} fold={fold_id} "
                    f"usd={result['mae_original']:.2f} "
                    f"tf={result['mae_transformed']:.4f}",
                    flush=True,
                )
    _write(
        OUT / "ames_fold_metrics.csv",
        [
            "method",
            "dataset",
            "rep",
            "fold",
            "d",
            "n",
            "hopkins",
            "branch",
            "mae_original_usd",
            "mae_transformed",
            "note",
        ],
        metrics,
    )
    _write(
        OUT / "ames_oof_predictions.csv",
        [
            "method",
            "dataset",
            "rep",
            "fold",
            "row_index",
            "y_true_usd",
            "y_pred_usd",
            "y_true_minmax",
            "y_pred_minmax",
        ],
        oof,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yacht-only", action="store_true")
    parser.add_argument("--ames-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.ames_only:
        run_yacht("calibrated")
    if not args.yacht_only:
        run_ames()


if __name__ == "__main__":
    main()
