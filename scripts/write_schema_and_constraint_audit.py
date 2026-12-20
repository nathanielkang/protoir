"""Executable schema dump plus joint-constraint and label-change audit."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loaders import load_dataset  # noqa: E402
from schema import PAPER_DATASETS, get_schema, snap_feature_matrix  # noqa: E402

OUT = ROOT / "results" / "schema_constraint_audit"


def _legal_ok(X, feature_names, schema):
    legal = schema.get("legal") or {}
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    n_illegal = 0
    n_checked = 0
    for field, codes in legal.items():
        if field not in name_to_idx:
            continue
        col = X[:, name_to_idx[field]]
        allowed = set(float(c) for c in codes)
        n_checked += len(col)
        n_illegal += int(sum(float(v) not in allowed for v in col))
    return n_checked, n_illegal


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    schema_rows = []
    constraint_rows = []
    for name in list(PAPER_DATASETS) + ["Yacht", "Ames"]:
        try:
            X, y, feature_names, schema = load_dataset(name)
        except FileNotFoundError:
            constraint_rows.append(
                {
                    "dataset": name,
                    "status": "missing",
                    "note": "dataset file missing",
                }
            )
            continue
        rec = get_schema(name) if name != "Ames" else schema
        schema_rows.append(
            {
                "dataset": name,
                "n": len(y),
                "d": X.shape[1],
                "features": "|".join(feature_names),
                "categorical": "|".join(schema.get("categorical") or ()),
                "ordinal": "|".join(schema.get("ordinal") or ()),
                "snap": "|".join(schema.get("snap") or ()),
                "target": schema.get("target", ""),
                "target_unit": schema.get("target_unit", ""),
                "report_scale": schema.get("report_scale", ""),
                "bodyfat_path": schema.get("bodyfat_path") or "",
            }
        )
        n_checked, n_illegal = _legal_ok(X, feature_names, schema)
        snapped = snap_feature_matrix(X, feature_names, schema)
        n_changed = int(np.sum(np.abs(snapped - X) > 1e-12))
        constraint_rows.append(
            {
                "dataset": name,
                "n": len(y),
                "d": X.shape[1],
                "legal_values_checked": n_checked,
                "illegal_source_values": n_illegal,
                "source_values_changed_by_snap": n_changed,
                "joint_constraint_enforced": "false",
                "label_change_audit": (
                    "source labels unchanged by loader; synthetic label changes "
                    "are written only when a protocol dump exists"
                ),
                "status": "MEASURED",
                "note": (
                    "schema executable; snapping is field-wise; no joint "
                    "combination check is applied after generation"
                ),
            }
        )
    schema_path = OUT / "executable_schema.csv"
    with schema_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "n",
                "d",
                "features",
                "categorical",
                "ordinal",
                "snap",
                "target",
                "target_unit",
                "report_scale",
                "bodyfat_path",
            ],
        )
        writer.writeheader()
        writer.writerows(schema_rows)
    constraint_path = OUT / "joint_constraint_audit.csv"
    fields = [
        "dataset",
        "n",
        "d",
        "legal_values_checked",
        "illegal_source_values",
        "source_values_changed_by_snap",
        "joint_constraint_enforced",
        "label_change_audit",
        "status",
        "note",
    ]
    with constraint_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(constraint_rows)
    (OUT / "schema.json").write_text(
        json.dumps(schema_rows, indent=2), encoding="utf-8"
    )
    print("wrote", schema_path, "n", len(schema_rows))
    print("wrote", constraint_path, "n", len(constraint_rows))


if __name__ == "__main__":
    main()
