"""Paper-protocol runner with artifact writers.

A later invocation fits the leakage-controlled protocol and writes:
  results/paper_protocol/oof_predictions.csv
  results/paper_protocol/region_indicators.csv
  results/paper_protocol/medoid_indices.csv
  results/paper_protocol/synthetic_rows.csv
  results/paper_protocol/fold_metrics.csv

Importing this file does not run the protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from artifacts import (  # noqa: E402
    artifact_paths,
    write_fold_metrics,
    write_medoid_indices,
    write_oof_predictions,
    write_region_indicators,
    write_run_manifest,
    write_synthetic_rows,
)
from loaders import load_dataset  # noqa: E402
from protoir import hopkins_cut_value, load_config  # noqa: E402
from protocol import TIE_RULE, quantile_bins, reported_mae, run_outer_fold  # noqa: E402
from schema import PAPER_DATASETS, get_schema  # noqa: E402

LOCKED_MEASURED = (
    ROOT / "results" / "hopkins_threshold_folds.csv",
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


def run(hopkins_cut="tables", bodyfat_path="anthropometric", out_dir=None, config_path=None):
    paths = artifact_paths(out_dir)
    for locked in LOCKED_MEASURED:
        if paths["dir"].resolve() == locked.parent.resolve() and paths["fold_metrics"].name == locked.name:
            raise RuntimeError("Refusing to overwrite a locked measured CSV.")

    cfg = {}
    if config_path:
        cfg, _ = load_config(config_path)
        hopkins_cut = cfg.get("hopkins_cut", hopkins_cut)
        bodyfat_path = cfg.get("bodyfat_path", bodyfat_path)

    cut_value = hopkins_cut_value(hopkins_cut)
    oof_rows = []
    region_rows = []
    medoid_rows = []
    synthetic_rows = []
    metric_rows = []

    for name in PAPER_DATASETS:
        path_flag = bodyfat_path if name == "BodyFat" else "anthropometric"
        X, y, feature_names, schema = load_dataset(name, bodyfat_path=path_flag)
        row_index = np.arange(len(y))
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
                    hopkins_cut=cut_value,
                )
                report = reported_mae(result, schema)
                print(
                    f"{name} rep={rep} fold={fold_id} "
                    f"H={result['hopkins']:.3f} branch={result['branch']} "
                    f"mae_orig={result['mae_original']:.4f} "
                    f"mae_tf={result['mae_transformed']:.4f}",
                    flush=True,
                )
                metric_rows.append({
                    "dataset": name,
                    "rep": rep,
                    "fold": fold_id,
                    "hopkins": f"{result['hopkins']:.6f}",
                    "hopkins_cut": cut_value,
                    "branch": result["branch"],
                    "n_inner": result["n_inner"],
                    "n_val": result["n_val"],
                    "n_test": result["n_test"],
                    "n_synthetic": result["n_synthetic"],
                    "mae_original": f"{result['mae_original']:.8f}",
                    "mae_transformed": f"{result['mae_transformed']:.8f}",
                    "report_scale": report["report_scale"],
                    "bodyfat_path": path_flag if name == "BodyFat" else "",
                    "silhouette": "" if result["silhouette"] is None else f"{result['silhouette']:.6f}",
                })
                for i, row_id in enumerate(result["idx_test"]):
                    oof_rows.append({
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "row_index": int(row_id),
                        "y_true": f"{result['y_test'][i]:.10g}",
                        "y_pred": f"{result['pred_test'][i]:.10g}",
                        "y_true_minmax": f"{result['y_test_minmax'][i]:.10g}",
                        "y_pred_minmax": f"{result['pred_test_minmax'][i]:.10g}",
                        "report_scale": report["report_scale"],
                        "hopkins_cut": cut_value,
                        "bodyfat_path": path_flag if name == "BodyFat" else "",
                    })
                    region_rows.append({
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "row_index": int(row_id),
                        "y_true": f"{result['y_test'][i]:.10g}",
                        "q25": f"{result['q25']:.10g}",
                        "q75": f"{result['q75']:.10g}",
                        "in_lower_25": int(result["in_lower_25"][i]),
                        "in_upper_25": int(result["in_upper_25"][i]),
                        "in_center_50": int(result["in_center_50"][i]),
                        "tie_rule": TIE_RULE,
                    })
                for item in result["medoid_rows"]:
                    medoid_rows.append({
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "prototype": item["prototype"],
                        "medoid_inner_index": item["medoid_inner_index"],
                        "medoid_row_index": item["medoid_row_index"],
                        "relevance": f"{item['relevance']:.8f}",
                        "cluster_size": item["cluster_size"],
                        "branch": result["branch"],
                        "hopkins": f"{result['hopkins']:.6f}",
                        "hopkins_cut": cut_value,
                    })
                syn_X = result["synthetic_X_original"]
                syn_y = result["synthetic_y_minmax"]
                for s_i in range(len(syn_y)):
                    synthetic_rows.append({
                        "dataset": name,
                        "rep": rep,
                        "fold": fold_id,
                        "syn_index": s_i,
                        "branch": result["branch"],
                        "snapped": int(bool(result["snapped"])),
                        "y_minmax": f"{syn_y[s_i]:.10g}",
                        "features_json": json.dumps(
                            {feature_names[j]: float(syn_X[s_i, j]) for j in range(len(feature_names))}
                        ),
                    })

    write_oof_predictions(oof_rows, paths["dir"])
    write_region_indicators(region_rows, paths["dir"])
    write_medoid_indices(medoid_rows, paths["dir"])
    write_synthetic_rows(synthetic_rows, paths["dir"])
    write_fold_metrics(metric_rows, paths["dir"])
    write_run_manifest(
        {
            "hopkins_cut": cut_value,
            "hopkins_cut_name": hopkins_cut,
            "bodyfat_path": bodyfat_path,
            "n_oof": len(oof_rows),
            "artifact_dir": str(paths["dir"]),
        },
        paths["dir"],
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description="ProtoIR paper protocol with artifact dump")
    parser.add_argument(
        "--hopkins-cut",
        default="tables",
        help="tables (0.6, default) or calibrated/method (0.73)",
    )
    parser.add_argument(
        "--bodyfat-path",
        default="anthropometric",
        choices=("anthropometric", "with_density", "printed"),
        help="anthropometric drops Density (d=13, default); with_density keeps Density (d=14)",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    paths = run(
        hopkins_cut=args.hopkins_cut,
        bodyfat_path=args.bodyfat_path,
        out_dir=args.out_dir,
        config_path=args.config,
    )
    print(f"Wrote artifacts under {paths['dir']}")


if __name__ == "__main__":
    main()
