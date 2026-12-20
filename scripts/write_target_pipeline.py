"""Document the target transform and inverse map for every loaded dataset."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loaders import load_dataset  # noqa: E402
from schema import PAPER_DATASETS  # noqa: E402

OUT = ROOT / "results" / "target_pipeline.csv"


def main():
    rows = []
    for name in list(PAPER_DATASETS) + ["Yacht", "Ames"]:
        try:
            _X, y, _names, schema = load_dataset(name)
        except FileNotFoundError:
            rows.append(
                {
                    "dataset": name,
                    "n": "",
                    "y_min": "",
                    "y_max": "",
                    "transform": "",
                    "inverse": "",
                    "report_scale": "",
                    "original_unit_from_saved_predictions": "missing",
                    "note": "dataset file missing",
                }
            )
            continue
        scaler = MinMaxScaler().fit(y.reshape(-1, 1))
        y_mm = scaler.transform(y.reshape(-1, 1)).ravel()
        y_back = scaler.inverse_transform(y_mm.reshape(-1, 1)).ravel()
        recon = float(np.max(np.abs(y_back - y)))
        original_status = "min-max inverse available"
        note = (
            "min-max fit on the evaluation fold's inner training targets; "
            "reported original MAE inverts that map"
        )
        if name == "Forest":
            note = (
                "Forest reports transformed-scale MAE; "
                "original hectare MAE is also regenerated from saved predictions"
            )
        if name == "Ames":
            note = (
                "Ames reports transformed-scale MAE; "
                "original USD MAE inverts the same min-max map"
            )
        rows.append(
            {
                "dataset": name,
                "n": len(y),
                "y_min": f"{float(np.min(y)):.10g}",
                "y_max": f"{float(np.max(y)):.10g}",
                "transform": "fold inner-train min-max to [0,1]",
                "inverse": "same fold min-max inverse to original unit",
                "roundtrip_max_abs": f"{recon:.3g}",
                "report_scale": schema.get("report_scale", "original"),
                "original_unit_from_saved_predictions": original_status,
                "note": note,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "n",
        "y_min",
        "y_max",
        "transform",
        "inverse",
        "roundtrip_max_abs",
        "report_scale",
        "original_unit_from_saved_predictions",
        "note",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", OUT, "n", len(rows))


if __name__ == "__main__":
    main()
