"""Regenerate overall, central, and tail MAE from paired out-of-fold predictions.

This script reads the paired out-of-fold predictions and tie-aware regional
membership indicators and writes regenerated per-fold metrics plus the
protocol summary. Overall and regional MAEs are the mean of five
repetition-level full-file MAEs: the five folds of each repetition are
concatenated, the slice MAE is computed on that full file, and the five
repetition MAEs are averaged.

Default inputs live in artifacts/:
  artifacts/oof_predictions.csv
  artifacts/region_indicators.csv

Expected prediction columns:
  dataset, method, rep, fold, row_index, y_true, y_pred
Optional report-scale columns:
  y_true_report, y_pred_report, report_scale
Optional min-max columns:
  y_true_minmax, y_pred_minmax
Optional region indicator columns:
  dataset, rep, fold, row_index, in_lower_5, in_upper_5,
  in_lower_25, in_upper_25, in_center_50

Usage:
  python scripts/regenerate_metrics_from_oof.py
  python scripts/regenerate_metrics_from_oof.py --oof PATH --regions PATH --out DIR
  python scripts/regenerate_metrics_from_oof.py --method ProtoIR
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
DEFAULT_OOF = CODE / "artifacts" / "oof_predictions.csv"
DEFAULT_REGIONS = CODE / "artifacts" / "region_indicators.csv"
DEFAULT_OUT = CODE / "results" / "oof_regen"


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "t", "yes", "y"}


def _quantile_masks(y: np.ndarray) -> dict[str, np.ndarray]:
    q05, q25, q75, q95 = np.quantile(y, [0.05, 0.25, 0.75, 0.95], method="linear")
    lower25 = y <= q25
    upper25 = y >= q75
    center50 = ~(lower25 | upper25)
    lower5 = y <= q05
    upper5 = y >= q95
    return {
        "lower25": lower25,
        "upper25": upper25,
        "tail25": lower25 | upper25,
        "center50": center50,
        "lower5": lower5,
        "upper5": upper5,
        "tail5": lower5 | upper5,
    }


def _region_key(row: dict) -> tuple:
    return (
        str(row["dataset"]),
        str(row.get("rep", "")),
        str(row.get("fold", "")),
        str(row["row_index"]),
    )


def _y_pair(row: dict, has_report: bool, has_minmax: bool, scale: str):
    if scale == "report" and has_report:
        return float(row["y_true_report"]), float(row["y_pred_report"])
    if scale == "transformed" and has_minmax:
        return float(row["y_true_minmax"]), float(row["y_pred_minmax"])
    return float(row["y_true"]), float(row["y_pred"])


def regenerate(
    oof_path: Path,
    region_path: Path | None,
    out_dir: Path,
    method: str | None = None,
) -> int:
    metric_fields = [
        "dataset",
        "method",
        "rep",
        "fold",
        "slice",
        "scale",
        "n",
        "mae",
        "note",
    ]

    if not oof_path.is_file():
        print("Missing out-of-fold predictions file:", oof_path)
        return 2

    oof_rows = _read_csv(oof_path)
    required = {"dataset", "row_index", "y_true", "y_pred"}
    if not oof_rows or not required.issubset(oof_rows[0].keys()):
        print("Out-of-fold file missing required columns:", sorted(required))
        return 2

    has_method = "method" in oof_rows[0]
    if method:
        if not has_method:
            print("--method given but out-of-fold file has no method column")
            return 2
        oof_rows = [r for r in oof_rows if str(r.get("method", "")) == method]
        if not oof_rows:
            print("No out-of-fold rows for method:", method)
            return 2

    has_report = {"y_true_report", "y_pred_report"}.issubset(oof_rows[0].keys())
    has_minmax = {"y_true_minmax", "y_pred_minmax"}.issubset(oof_rows[0].keys())

    region_map: dict[tuple, dict] = {}
    region_source = "fold_test_quantile_tie_aware"
    if region_path is not None and region_path.is_file():
        for row in _read_csv(region_path):
            region_map[_region_key(row)] = row
        region_source = "region_indicators_file"

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in oof_rows:
        key = (
            str(row["dataset"]),
            str(row.get("method", "all")) if has_method else "all",
            str(row.get("rep", "")),
            str(row.get("fold", "")),
        )
        groups[key].append(row)

    metric_rows: list[dict] = []
    for (dataset, meth, rep, fold), rows in sorted(groups.items()):
        report_scale = str(
            rows[0].get("report_scale", "original" if not has_report else "report")
        )
        scale_name = "report" if has_report else "original"
        y_true = np.asarray(
            [_y_pair(r, has_report, has_minmax, scale_name)[0] for r in rows],
            dtype=float,
        )
        y_pred = np.asarray(
            [_y_pair(r, has_report, has_minmax, scale_name)[1] for r in rows],
            dtype=float,
        )

        if region_map:
            lower25, upper25, center50 = [], [], []
            lower5, upper5 = [], []
            has_5_cols = True
            for r in rows:
                info = region_map.get(_region_key(r))
                if info is None:
                    print("Region indicator missing for:", _region_key(r))
                    return 2
                lower25.append(_as_bool(info.get("in_lower_25", False)))
                upper25.append(_as_bool(info.get("in_upper_25", False)))
                center50.append(_as_bool(info.get("in_center_50", False)))
                if "in_lower_5" in info and "in_upper_5" in info:
                    lower5.append(_as_bool(info.get("in_lower_5", False)))
                    upper5.append(_as_bool(info.get("in_upper_5", False)))
                else:
                    has_5_cols = False
            masks = {
                "lower25": np.asarray(lower25, dtype=bool),
                "upper25": np.asarray(upper25, dtype=bool),
                "center50": np.asarray(center50, dtype=bool),
            }
            masks["tail25"] = masks["lower25"] | masks["upper25"]
            if has_5_cols:
                masks["lower5"] = np.asarray(lower5, dtype=bool)
                masks["upper5"] = np.asarray(upper5, dtype=bool)
                masks["tail5"] = masks["lower5"] | masks["upper5"]
            else:
                qmasks = _quantile_masks(y_true)
                masks["lower5"] = qmasks["lower5"]
                masks["upper5"] = qmasks["upper5"]
                masks["tail5"] = qmasks["tail5"]
        else:
            masks = _quantile_masks(y_true)

        slices = [
            ("overall", np.ones(y_true.shape[0], dtype=bool)),
            ("center50", masks["center50"]),
            ("lower25", masks["lower25"]),
            ("upper25", masks["upper25"]),
            ("tail25", masks["tail25"]),
            ("lower5", masks["lower5"]),
            ("upper5", masks["upper5"]),
            ("tail5", masks["tail5"]),
        ]
        scale_pairs = [(report_scale if has_report else "original", y_true, y_pred)]
        if has_minmax and not has_report:
            y_true_mm = np.asarray([float(r["y_true_minmax"]) for r in rows], dtype=float)
            y_pred_mm = np.asarray([float(r["y_pred_minmax"]) for r in rows], dtype=float)
            scale_pairs.append(("transformed", y_true_mm, y_pred_mm))

        for scale, yt, yp in scale_pairs:
            for name, mask in slices:
                n = int(np.sum(mask))
                mae = _mae(yt[mask], yp[mask])
                metric_rows.append(
                    {
                        "dataset": dataset,
                        "method": meth,
                        "rep": rep,
                        "fold": fold,
                        "slice": name,
                        "scale": scale,
                        "n": str(n),
                        "mae": "" if math.isnan(mae) else f"{mae:.10g}",
                        "note": f"region_source={region_source}",
                    }
                )

    out_csv = out_dir / "oof_regenerated_metrics.csv"
    _write_csv(out_csv, metric_fields, metric_rows)
    print(f"Wrote {len(metric_rows)} metric rows to {out_csv}")

    protocol_rows = _protocol_summary(
        oof_rows, region_map, has_report, has_method
    )
    protocol_fields = [
        "dataset",
        "method",
        "scale",
        "mae_overall",
        "mae_center50",
        "mae_tail25",
        "mae_lower5",
        "mae_upper5",
        "mae_tail5_unweighted",
        "n_repetitions",
    ]
    protocol_csv = out_dir / "oof_protocol_summary.csv"
    _write_csv(protocol_csv, protocol_fields, protocol_rows)
    print(f"Wrote {len(protocol_rows)} protocol rows to {protocol_csv}")
    return 0


def _protocol_summary(
    oof_rows: list[dict],
    region_map: dict[tuple, dict],
    has_report: bool,
    has_method: bool,
) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in oof_rows:
        key = (
            str(row["dataset"]),
            str(row.get("method", "all")) if has_method else "all",
            str(row.get("rep", "")),
        )
        grouped[key].append(row)

    buckets: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    scales: dict[tuple[str, str], str] = {}
    for (dataset, meth, _rep), rows in grouped.items():
        n = max(int(r["row_index"]) for r in rows) + 1
        y_true = np.empty(n, dtype=float)
        y_pred = np.empty(n, dtype=float)
        lower25 = np.zeros(n, dtype=bool)
        upper25 = np.zeros(n, dtype=bool)
        center50 = np.zeros(n, dtype=bool)
        lower5 = np.zeros(n, dtype=bool)
        upper5 = np.zeros(n, dtype=bool)
        for r in rows:
            i = int(r["row_index"])
            if has_report:
                y_true[i] = float(r["y_true_report"])
                y_pred[i] = float(r["y_pred_report"])
            else:
                y_true[i] = float(r["y_true"])
                y_pred[i] = float(r["y_pred"])
            info = region_map.get(_region_key(r)) if region_map else None
            if region_map:
                if info is None:
                    raise SystemExit(f"Region indicator missing for: {_region_key(r)}")
                lower25[i] = _as_bool(info.get("in_lower_25", False))
                upper25[i] = _as_bool(info.get("in_upper_25", False))
                center50[i] = _as_bool(info.get("in_center_50", False))
                if "in_lower_5" in info and "in_upper_5" in info:
                    lower5[i] = _as_bool(info.get("in_lower_5", False))
                    upper5[i] = _as_bool(info.get("in_upper_5", False))
                else:
                    qmasks = _quantile_masks(y_true)
                    lower5 = qmasks["lower5"]
                    upper5 = qmasks["upper5"]
            else:
                qmasks = _quantile_masks(
                    np.asarray(
                        [
                            float(rr["y_true_report"] if has_report else rr["y_true"])
                            for rr in rows
                        ],
                        dtype=float,
                    )
                )
        if not region_map:
            y_for_q = y_true
            qmasks = _quantile_masks(y_for_q)
            lower25 = qmasks["lower25"]
            upper25 = qmasks["upper25"]
            center50 = qmasks["center50"]
            lower5 = qmasks["lower5"]
            upper5 = qmasks["upper5"]
        tail25 = lower25 | upper25
        key = (dataset, meth)
        scales[key] = str(
            rows[0].get("report_scale", "original" if not has_report else "report")
        )
        buckets[key]["overall"].append(_mae(y_true, y_pred))
        buckets[key]["center50"].append(_mae(y_true[center50], y_pred[center50]))
        buckets[key]["tail25"].append(_mae(y_true[tail25], y_pred[tail25]))
        lo5 = _mae(y_true[lower5], y_pred[lower5])
        hi5 = _mae(y_true[upper5], y_pred[upper5])
        buckets[key]["lower5"].append(lo5)
        buckets[key]["upper5"].append(hi5)
        buckets[key]["tail5"].append(0.5 * (lo5 + hi5))

    out_rows: list[dict] = []
    for dataset, meth in sorted(buckets):
        vals = buckets[(dataset, meth)]
        out_rows.append(
            {
                "dataset": dataset,
                "method": meth,
                "scale": scales[(dataset, meth)],
                "mae_overall": f"{float(np.mean(vals['overall'])):.8f}",
                "mae_center50": f"{float(np.mean(vals['center50'])):.8f}",
                "mae_tail25": f"{float(np.mean(vals['tail25'])):.8f}",
                "mae_lower5": f"{float(np.mean(vals['lower5'])):.8f}",
                "mae_upper5": f"{float(np.mean(vals['upper5'])):.8f}",
                "mae_tail5_unweighted": f"{float(np.mean(vals['tail5'])):.8f}",
                "n_repetitions": str(len(vals["overall"])),
            }
        )
    return out_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, default=DEFAULT_OOF)
    parser.add_argument("--regions", type=Path, default=DEFAULT_REGIONS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--method", type=str, default=None)
    args = parser.parse_args(argv)
    regions = args.regions if args.regions else None
    return regenerate(args.oof, regions, args.out, method=args.method)


if __name__ == "__main__":
    sys.exit(main())
