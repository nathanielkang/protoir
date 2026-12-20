"""Executable feature schema for the eight ProtoIR benchmarks.

Each record lists predictors, coding, whether a field is snapped after
generation, and the target scale used for reporting. Snapping is applied
only where the method text marks a field as snapped: Forest grid, month,
and weekday, and AutoMPG cylinder and origin codes. Energy and SocMob
coded fields stay numeric and are not snapped.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

# Forest file stores month, weekday, and grid as integer codes.
FOREST_LEGAL = {
    "X": tuple(range(1, 10)),
    "Y": (2, 3, 4, 5, 6, 7, 8, 9),
    "Month": tuple(range(1, 13)),
    "Day": tuple(range(1, 8)),
}

AUTOMPG_LEGAL = {
    "cylinders": (0, 1, 2, 3, 4),
    "origin": (0, 1, 2),
}

BODYFAT_PRINTED_FEATURES = (
    "Density",
    "Age",
    "Weight",
    "Height",
    "Neck",
    "Chest",
    "Abdomen",
    "Hip",
    "Thigh",
    "Knee",
    "Ankle",
    "Biceps",
    "Forearm",
    "Wrist",
)

BODYFAT_ANTHROPOMETRIC_FEATURES = tuple(
    name for name in BODYFAT_PRINTED_FEATURES if name != "Density"
)

SOCMOB_CATEGORICALS = (
    "fathers_occupation",
    "sons_occupation",
    "family_structure",
    "race",
)

SCHEMA = {
    "Forest": {
        "file": "forestFires_clean.csv",
        "target": "Area",
        "d": 12,
        "features": (
            "X",
            "Y",
            "Month",
            "Day",
            "FFMC",
            "DMC",
            "DC",
            "ISI",
            "Temp",
            "RH",
            "Wind",
            "Rain",
        ),
        "coding": {
            "X": "integer grid code",
            "Y": "integer grid code",
            "Month": "integer month code",
            "Day": "integer weekday code",
            "FFMC": "numeric",
            "DMC": "numeric",
            "DC": "numeric",
            "ISI": "numeric",
            "Temp": "numeric",
            "RH": "numeric",
            "Wind": "numeric",
            "Rain": "numeric",
        },
        "snap": ("X", "Y", "Month", "Day"),
        "legal": FOREST_LEGAL,
        "categorical": ("Month", "Day"),
        "ordinal": ("X", "Y"),
        "target_unit": "burned area",
        "report_scale": "transformed",
        "also_emit_transformed_mae": True,
        "bodyfat_path": None,
    },
    "BodyFat": {
        "file": "bodyfat.csv",
        "target": "class",
        "d": 13,
        "features": BODYFAT_ANTHROPOMETRIC_FEATURES,
        "coding": {name: "numeric" for name in BODYFAT_ANTHROPOMETRIC_FEATURES},
        "snap": (),
        "legal": {},
        "target_unit": "body fat percentage",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": "anthropometric",
    },
    "BodyFat_anthropometric": {
        "file": "bodyfat.csv",
        "target": "class",
        "d": 13,
        "features": BODYFAT_ANTHROPOMETRIC_FEATURES,
        "coding": {name: "numeric" for name in BODYFAT_ANTHROPOMETRIC_FEATURES},
        "snap": (),
        "legal": {},
        "target_unit": "body fat percentage",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": "anthropometric",
    },
    "BodyFat_with_density": {
        "file": "bodyfat.csv",
        "target": "class",
        "d": 14,
        "features": BODYFAT_PRINTED_FEATURES,
        "coding": {name: "numeric" for name in BODYFAT_PRINTED_FEATURES},
        "snap": (),
        "legal": {},
        "target_unit": "body fat percentage",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": "with_density",
    },
    "AutoMPG": {
        "file": "auto_mpg.csv",
        "target": "class",
        "d": 7,
        "features": (
            "cylinders",
            "displacement",
            "horsepower",
            "weight",
            "acceleration",
            "model",
            "origin",
        ),
        "coding": {
            "cylinders": "integer code 0 to 4",
            "displacement": "numeric",
            "horsepower": "numeric",
            "weight": "numeric",
            "acceleration": "numeric",
            "model": "numeric",
            "origin": "integer code 0 to 2",
        },
        "snap": ("cylinders", "origin"),
        "legal": AUTOMPG_LEGAL,
        "categorical": ("origin",),
        "ordinal": ("cylinders",),
        "target_unit": "miles per gallon",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": None,
    },
    "Debutanizer": {
        "file": "debutanizer.csv",
        "target": "target",
        "d": 7,
        "features": ("u1", "u2", "u3", "u4", "u5", "u6", "u7"),
        "coding": {f"u{i}": "numeric" for i in range(1, 8)},
        "snap": (),
        "legal": {},
        "target_unit": "butane content as given in the source file",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": None,
    },
    "Superconduct": {
        "file": "superconduct.csv",
        "target": "critical_temp",
        "d": 81,
        "features": None,
        "coding": {"*": "numeric"},
        "snap": (),
        "legal": {},
        "target_unit": "kelvin",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": None,
    },
    "California": {
        "file": "california_housing.csv",
        "target": "target",
        "d": 8,
        "features": (
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude",
        ),
        "coding": {
            "MedInc": "numeric",
            "HouseAge": "numeric",
            "AveRooms": "numeric",
            "AveBedrms": "numeric",
            "Population": "numeric",
            "AveOccup": "numeric",
            "Latitude": "numeric",
            "Longitude": "numeric",
        },
        "snap": (),
        "legal": {},
        "target_unit": "median house value in USD 100000, censored at 5.00001",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": None,
    },
    "Energy": {
        "file": "energy.csv",
        "target": "Y1",
        "d": 8,
        "features": ("X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"),
        "coding": {
            "X1": "numeric design-grid value",
            "X2": "numeric design-grid value",
            "X3": "numeric design-grid value",
            "X4": "numeric design-grid value",
            "X5": "numeric design-grid value",
            "X6": "orientation code, entered as a number",
            "X7": "glazing area, entered as a number",
            "X8": "glazing-area distribution code, entered as a number",
        },
        "snap": (),
        "legal": {},
        "categorical": ("X6", "X8"),
        "ordinal": ("X7",),
        "target_unit": "heating load in kWh per square metre",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": None,
    },
    "SocMob": {
        "file": "socmob.csv",
        "target": "counts_for_sons_current_occupation",
        "d": 5,
        "features": SOCMOB_CATEGORICALS + ("counts_for_sons_first_occupation",),
        "coding": {
            "fathers_occupation": "integer code, entered as a number",
            "sons_occupation": "integer code, entered as a number",
            "family_structure": "integer code, entered as a number",
            "race": "integer code, entered as a number",
            "counts_for_sons_first_occupation": "numeric",
        },
        "snap": (),
        "legal": {},
        "categorical": SOCMOB_CATEGORICALS,
        "target_unit": "count for the son's current occupation",
        "report_scale": "original",
        "also_emit_transformed_mae": False,
        "bodyfat_path": None,
    },
}

PAPER_DATASETS = (
    "Forest",
    "BodyFat",
    "AutoMPG",
    "Debutanizer",
    "Superconduct",
    "California",
    "Energy",
    "SocMob",
)

SCHEMA["Yacht"] = {
    "file": "yacht.csv",
    "target": "Residuary.resistance",
    "d": 6,
    "features": (
        "Logitudinal.position",
        "Prismatic.coefficient",
        "Length.displacement.ratio",
        "Beam.draught.ratio",
        "Length.beam.ratio",
        "Froude.number",
    ),
    "coding": {
        "Logitudinal.position": "numeric",
        "Prismatic.coefficient": "numeric",
        "Length.displacement.ratio": "numeric",
        "Beam.draught.ratio": "numeric",
        "Length.beam.ratio": "numeric",
        "Froude.number": "numeric",
    },
    "snap": (),
    "legal": {},
    "categorical": (),
    "ordinal": (),
    "target_unit": "residuary resistance",
    "report_scale": "original",
    "also_emit_transformed_mae": False,
    "bodyfat_path": None,
}

SCHEMA["Ames"] = {
    "file": "ames_housing.csv",
    "target": "SalePrice",
    "d": None,
    "features": None,
    "coding": {"*": "numeric attributes and one-hot nominals"},
    "snap": ("one_hot_nominals",),
    "legal": {},
    "categorical": (),
    "ordinal": (),
    "target_unit": "sale price in USD; reported errors are on a transformed scale",
    "report_scale": "transformed",
    "also_emit_transformed_mae": True,
    "bodyfat_path": None,
}


def get_schema(name, bodyfat_path="anthropometric"):
    """Return a schema record. BodyFat default excludes Density (anthropometric d=13)."""
    if name == "BodyFat":
        if bodyfat_path in (None, "anthropometric", "default"):
            rec = deepcopy(SCHEMA["BodyFat"])
        elif bodyfat_path in ("with_density", "printed", "legacy_d14"):
            rec = deepcopy(SCHEMA["BodyFat_with_density"])
        else:
            raise ValueError(f"Unknown bodyfat_path: {bodyfat_path}")
    elif name not in SCHEMA:
        raise KeyError(f"Unknown dataset schema: {name}")
    else:
        rec = deepcopy(SCHEMA[name])
    rec.setdefault("categorical", ())
    rec.setdefault("ordinal", ())
    rec.setdefault("snap", ())
    rec.setdefault("legal", {})
    return rec


def mixed_type_mask(feature_names, schema):
    """Boolean mask: True for declared categorical or ordinal codes."""
    marked = set(schema.get("categorical") or ()) | set(schema.get("ordinal") or ())
    return np.asarray([name in marked for name in feature_names], dtype=bool)


def snap_to_legal(values, legal):
    """Round each value to the nearest legal code."""
    values = np.asarray(values, dtype=float)
    legal = np.asarray(legal, dtype=float)
    if legal.size == 0:
        return values
    idx = np.abs(values.reshape(-1, 1) - legal.reshape(1, -1)).argmin(axis=1)
    return legal[idx]


def snap_feature_matrix(X, feature_names, schema):
    """Snap marked fields in original feature units. Other fields stay numeric."""
    X = np.asarray(X, dtype=float).copy()
    if X.size == 0:
        return X
    snap_fields = set(schema.get("snap") or ())
    legal = schema.get("legal") or {}
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    for field in snap_fields:
        if field not in name_to_idx or field not in legal:
            continue
        col = name_to_idx[field]
        X[:, col] = snap_to_legal(X[:, col], legal[field])
    return X


def schema_table_rows():
    """Rows a later audit can print: columns, coding, snap, target scale."""
    rows = []
    for name in PAPER_DATASETS:
        rec = get_schema(name)
        rows.append(
            {
                "dataset": name,
                "d": rec["d"],
                "features": list(rec["features"]) if rec["features"] else ["*"],
                "snap": list(rec["snap"]),
                "target": rec["target"],
                "target_unit": rec["target_unit"],
                "report_scale": rec["report_scale"],
            }
        )
    return rows
