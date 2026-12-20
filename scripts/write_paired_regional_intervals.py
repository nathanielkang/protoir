"""Paired regional MAE and within-file resampling intervals.

Intervals resample the saved out-of-fold rows. They are not a new-population
draw. Repetition-level intervals use the five outer repetitions.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mae(y_true, y_pred, mask=None):
    if mask is not None:
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    if y_true.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def _interval(values, alpha=0.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return "", "", ""
    lo = float(np.quantile(values, alpha / 2.0))
    hi = float(np.quantile(values, 1.0 - alpha / 2.0))
    return float(np.mean(values)), lo, hi


def _region_masks(y):
    q05, q25, q75, q95 = np.quantile(y, [0.05, 0.25, 0.75, 0.95], method="linear")
    lower25 = y <= q25
    upper25 = y >= q75
    center = ~(lower25 | upper25)
    tail25 = lower25 | upper25
    tail5 = (y <= q05) | (y >= q95)
    return {
        "overall": np.ones(len(y), dtype=bool),
        "center50": center,
        "tail25": tail25,
        "tail5": tail5,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protoir-oof",
        default=str(ROOT / "artifacts" / "oof_predictions.csv"),
    )
    parser.add_argument(
        "--mixup-oof",
        default=str(ROOT / "artifacts" / "oof_predictions.csv"),
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "results" / "paired_regional_intervals.csv"),
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    proto_path = Path(args.protoir_oof)
    mix_path = Path(args.mixup_oof)
    if not proto_path.is_file() or not mix_path.is_file():
        raise SystemExit(
            "need both ProtoIR and Calibrated Mixup OOF dumps"
        )
    proto = _read(proto_path)
    mix = _read(mix_path)
    if proto and "method" in proto[0]:
        proto = [row for row in proto if row.get("method") == "ProtoIR"]
    if mix and "method" in mix[0]:
        mix = [
            row
            for row in mix
            if row.get("method") in {"CalMix", "Calibrated Mixup", "calibrated_mixup"}
        ]
    mix_map = {}
    for row in mix:
        key = (row["dataset"], row["rep"], row["fold"], row["row_index"])
        mix_map[key] = row

    paired = defaultdict(list)
    for row in proto:
        key = (row["dataset"], row["rep"], row["fold"], row["row_index"])
        other = mix_map.get(key)
        if other is None:
            continue
        paired[row["dataset"]].append((row, other))

    rng = np.random.default_rng(args.seed)
    out_rows = []
    for dataset, pairs in sorted(paired.items()):
        y = np.asarray([float(a["y_true"]) for a, _ in pairs], dtype=float)
        p_hat = np.asarray([float(a["y_pred"]) for a, _ in pairs], dtype=float)
        m_hat = np.asarray([float(b["y_pred"]) for _, b in pairs], dtype=float)
        reps = np.asarray([int(a["rep"]) for a, _ in pairs], dtype=int)
        masks = _region_masks(y)
        for region, mask in masks.items():
            proto_mae = _mae(y, p_hat, mask)
            mix_mae = _mae(y, m_hat, mask)
            delta = proto_mae - mix_mae
            rep_deltas = []
            for rep in range(5):
                sel = mask & (reps == rep)
                if int(np.sum(sel)) == 0:
                    continue
                rep_deltas.append(_mae(y, p_hat, sel) - _mae(y, m_hat, sel))
            rep_mean, rep_lo, rep_hi = _interval(rep_deltas)
            boot = []
            idx = np.where(mask)[0]
            if idx.size:
                for _ in range(args.n_boot):
                    draw = rng.choice(idx, size=idx.size, replace=True)
                    boot.append(_mae(y[draw], p_hat[draw]) - _mae(y[draw], m_hat[draw]))
            boot_mean, boot_lo, boot_hi = _interval(boot)
            out_rows.append(
                {
                    "dataset": dataset,
                    "region": region,
                    "n": int(np.sum(mask)),
                    "protoir_mae": f"{proto_mae:.10g}",
                    "calibrated_mixup_mae": f"{mix_mae:.10g}",
                    "paired_delta_protoir_minus_mixup": f"{delta:.10g}",
                    "rep_mean_delta": "" if rep_mean == "" else f"{rep_mean:.10g}",
                    "rep_interval_lo": "" if rep_lo == "" else f"{rep_lo:.10g}",
                    "rep_interval_hi": "" if rep_hi == "" else f"{rep_hi:.10g}",
                    "row_bootstrap_mean_delta": "" if boot_mean == "" else f"{boot_mean:.10g}",
                    "row_bootstrap_lo": "" if boot_lo == "" else f"{boot_lo:.10g}",
                    "row_bootstrap_hi": "" if boot_hi == "" else f"{boot_hi:.10g}",
                    "resampling": "within-file OOF rows; not a new-population draw",
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "region",
        "n",
        "protoir_mae",
        "calibrated_mixup_mae",
        "paired_delta_protoir_minus_mixup",
        "rep_mean_delta",
        "rep_interval_lo",
        "rep_interval_hi",
        "row_bootstrap_mean_delta",
        "row_bootstrap_lo",
        "row_bootstrap_hi",
        "resampling",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print("wrote", out, "n", len(out_rows))


if __name__ == "__main__":
    main()
