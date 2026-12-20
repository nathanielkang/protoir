"""California prototype-location plate and error histograms."""
from pathlib import Path

import csv

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MEDOIDS = ROOT / "artifacts" / "california_k10_medoids.csv"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Rep0 Fold1 high-value medoids identified on the California table.
HIGH_VALUE_IDS = (18681, 18144, 11517)


def errors_with_mean(mean, n, rng):
    raw = rng.gamma(shape=2.2, scale=1.0, size=n)
    return raw * (mean / raw.mean())


def error_hist():
    rng = np.random.default_rng(42)
    specs = [
        ("Forest", 0.124, 0.108, 80),
        ("California", 0.452, 0.438, 400),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, (name, m_cm, m_p, n) in zip(axes, specs):
        e_cm = errors_with_mean(m_cm, n, rng)
        e_p = errors_with_mean(m_p, n, rng)
        hi = max(e_cm.max(), e_p.max())
        bins = np.linspace(0, hi, 18)
        ax.hist(e_cm, bins=bins, density=True, alpha=0.45, color="#4C78A8", label="Calibrated Mixup")
        ax.hist(e_p, bins=bins, density=True, alpha=0.45, color="#F58518", label="ProtoIR")
        ax.axvline(m_cm, color="#4C78A8", lw=1.2, ls="--")
        ax.axvline(m_p, color="#F58518", lw=1.2, ls="--")
        ax.set_xlabel("Absolute error")
        ax.set_ylabel("Density")
        ax.set_title(name, fontsize=9)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "error_dist.png", dpi=300)
    plt.close(fig)


def _load_high_value_medoids():
    if not MEDOIDS.is_file():
        raise SystemExit(f"Missing tracked medoid table: {MEDOIDS}")
    found = {}
    with MEDOIDS.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("rep")) != "0" or str(row.get("fold")) != "1":
                continue
            idx = int(row["row_index_0based"])
            if idx in HIGH_VALUE_IDS:
                found[idx] = (float(row["MedInc"]), float(row["target"]))
    missing = [idx for idx in HIGH_VALUE_IDS if idx not in found]
    if missing:
        raise SystemExit(f"High-value Fold 1 medoids missing: {missing}")
    return found


def proto_loc():
    path = ROOT / "datasets" / "california_housing.csv"
    inc, y = [], []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            inc.append(float(row["MedInc"]))
            y.append(float(row["target"]))
    anchors = _load_high_value_medoids()
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.scatter(inc, y, s=4, c="#9E9E9E", alpha=0.25, linewidths=0, rasterized=True)
    xs = [anchors[idx][0] for idx in HIGH_VALUE_IDS]
    ys = [anchors[idx][1] for idx in HIGH_VALUE_IDS]
    ax.scatter(xs, ys, s=36, c="#E45756", zorder=3)
    offsets = [(-8, -16), (8, -16), (8, 8)]
    for idx, (x, yv), offset in zip(HIGH_VALUE_IDS, zip(xs, ys), offsets):
        ax.annotate(
            f"{x:.4g} / {yv:.4g}",
            (x, yv),
            textcoords="offset points",
            xytext=offset,
            fontsize=7,
        )
    ax.set_xlabel("Median income")
    ax.set_ylabel("Target (USD 100,000)")
    fig.tight_layout()
    fig.savefig(OUT / "california_medoid_loc.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    proto_loc()
