"""Writers for a later paper-protocol run.

These functions only write files. They do not fit models or score folds.
Call them after a run that produced out-of-fold predictions, region
indicators, medoid indices, and synthetic rows.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_DIR = ROOT / "results" / "paper_protocol"


def artifact_paths(out_dir=None):
    out = Path(out_dir) if out_dir is not None else DEFAULT_ARTIFACT_DIR
    return {
        "dir": out,
        "oof_predictions": out / "oof_predictions.csv",
        "region_indicators": out / "region_indicators.csv",
        "medoid_indices": out / "medoid_indices.csv",
        "synthetic_rows": out / "synthetic_rows.csv",
        "fold_metrics": out / "fold_metrics.csv",
        "run_manifest": out / "run_manifest.json",
    }


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_oof_predictions(rows, out_dir=None):
    paths = artifact_paths(out_dir)
    fields = [
        "dataset",
        "rep",
        "fold",
        "row_index",
        "y_true",
        "y_pred",
        "y_true_minmax",
        "y_pred_minmax",
        "report_scale",
        "hopkins_cut",
        "bodyfat_path",
    ]
    _write_csv(paths["oof_predictions"], fields, rows)
    return paths["oof_predictions"]


def write_region_indicators(rows, out_dir=None):
    paths = artifact_paths(out_dir)
    fields = [
        "dataset",
        "rep",
        "fold",
        "row_index",
        "y_true",
        "q25",
        "q75",
        "in_lower_25",
        "in_upper_25",
        "in_center_50",
        "tie_rule",
    ]
    _write_csv(paths["region_indicators"], fields, rows)
    return paths["region_indicators"]


def write_medoid_indices(rows, out_dir=None):
    paths = artifact_paths(out_dir)
    fields = [
        "dataset",
        "rep",
        "fold",
        "prototype",
        "medoid_inner_index",
        "medoid_row_index",
        "relevance",
        "cluster_size",
        "branch",
        "hopkins",
        "hopkins_cut",
    ]
    _write_csv(paths["medoid_indices"], fields, rows)
    return paths["medoid_indices"]


def write_synthetic_rows(rows, out_dir=None):
    paths = artifact_paths(out_dir)
    fields = [
        "dataset",
        "rep",
        "fold",
        "syn_index",
        "branch",
        "snapped",
        "y_minmax",
        "features_json",
    ]
    _write_csv(paths["synthetic_rows"], fields, rows)
    return paths["synthetic_rows"]


def write_fold_metrics(rows, out_dir=None):
    paths = artifact_paths(out_dir)
    fields = [
        "dataset",
        "rep",
        "fold",
        "hopkins",
        "hopkins_cut",
        "branch",
        "n_inner",
        "n_val",
        "n_test",
        "n_synthetic",
        "mae_original",
        "mae_transformed",
        "report_scale",
        "bodyfat_path",
        "silhouette",
    ]
    _write_csv(paths["fold_metrics"], fields, rows)
    return paths["fold_metrics"]


def write_run_manifest(payload, out_dir=None):
    paths = artifact_paths(out_dir)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    with paths["run_manifest"].open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return paths["run_manifest"]
