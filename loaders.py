"""Dataset loaders aligned with the executable schema.

BodyFat defaults to the anthropometric path (d=13, Density excluded),
matching the default benchmark tables. The legacy Density-included path (d=14)
remains selectable via bodyfat_path="with_density". SocMob string
categoricals are integer-coded. Loaders do not snap; snapping happens after
generation.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from schema import (
    PAPER_DATASETS,
    SOCMOB_CATEGORICALS,
    get_schema,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"


def _read_rows(filename):
    path = DATA / filename
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty dataset file: {path}")
    return rows, list(rows[0].keys())


def _encode_socmob(rows):
    maps = {}
    for col in SOCMOB_CATEGORICALS:
        levels = sorted({row[col] for row in rows})
        maps[col] = {level: i for i, level in enumerate(levels)}
    feature_names = list(SOCMOB_CATEGORICALS) + ["counts_for_sons_first_occupation"]
    x_rows, y_rows = [], []
    for row in rows:
        try:
            y = float(row["counts_for_sons_current_occupation"])
            x = [float(maps[col][row[col]]) for col in SOCMOB_CATEGORICALS]
            x.append(float(row["counts_for_sons_first_occupation"]))
        except (TypeError, ValueError, KeyError):
            continue
        if np.isnan(y) or any(np.isnan(v) for v in x):
            continue
        x_rows.append(x)
        y_rows.append(y)
    return (
        np.asarray(x_rows, dtype=float),
        np.asarray(y_rows, dtype=float),
        feature_names,
        maps,
    )


def _is_number(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _load_ames(rows, header, schema):
    """Numeric columns stay numeric; remaining predictors are one-hot coded."""
    target = schema["target"]
    skip = {target, "Order", "PID"}
    predictors = [c for c in header if c not in skip]
    numeric_cols = []
    nominal_cols = []
    for col in predictors:
        values = [row[col] for row in rows if row.get(col) not in (None, "", "NA")]
        if values and all(_is_number(v) for v in values):
            numeric_cols.append(col)
        else:
            nominal_cols.append(col)
    maps = {}
    for col in nominal_cols:
        levels = sorted({row[col] for row in rows if row.get(col) not in (None, "")})
        maps[col] = levels
    feature_names = list(numeric_cols)
    one_hot_groups = {}
    for col in nominal_cols:
        start = len(feature_names)
        names = [f"{col}={level}" for level in maps[col]]
        feature_names.extend(names)
        one_hot_groups[col] = (start, start + len(names))
    x_rows, y_rows = [], []
    for row in rows:
        try:
            y = float(row[target])
            x = []
            ok = True
            for col in numeric_cols:
                raw = row[col]
                if raw in (None, "", "NA"):
                    ok = False
                    break
                x.append(float(raw))
            if not ok:
                continue
            for col in nominal_cols:
                raw = row[col]
                if raw in (None, ""):
                    ok = False
                    break
                for level in maps[col]:
                    x.append(1.0 if raw == level else 0.0)
            if not ok:
                continue
        except (TypeError, ValueError, KeyError):
            continue
        if np.isnan(y) or any(np.isnan(v) for v in x):
            continue
        x_rows.append(x)
        y_rows.append(y)
    schema["features"] = tuple(feature_names)
    schema["d"] = len(feature_names)
    schema["numeric_cols"] = tuple(numeric_cols)
    schema["nominal_cols"] = tuple(nominal_cols)
    schema["one_hot_groups"] = one_hot_groups
    schema["encoding"] = maps
    return (
        np.asarray(x_rows, dtype=float),
        np.asarray(y_rows, dtype=float),
        feature_names,
        schema,
    )


def snap_ames_one_hot(X, schema):
    """Snap each one-hot block to a vertex: argmax becomes 1, others 0."""
    X = np.asarray(X, dtype=float).copy()
    groups = schema.get("one_hot_groups") or {}
    for _col, (start, end) in groups.items():
        block = X[:, start:end]
        winner = np.argmax(block, axis=1)
        block[:] = 0.0
        block[np.arange(len(X)), winner] = 1.0
        X[:, start:end] = block
    return X


def load_dataset(name, bodyfat_path="anthropometric"):
    """Load one benchmark as (X, y, feature_names, schema).

    bodyfat_path:
      anthropometric  - drop Density, d=13 (default)
      with_density    - keep Density, d=14 (legacy)
    """
    schema = get_schema(name, bodyfat_path=bodyfat_path)
    rows, header = _read_rows(schema["file"])

    if name == "Ames":
        return _load_ames(rows, header, schema)

    if name == "SocMob":
        X, y, feature_names, encoding = _encode_socmob(rows)
        schema["encoding"] = encoding
        schema["features"] = tuple(feature_names)
        return X, y, feature_names, schema

    target = schema["target"]
    if schema["features"] is None:
        feature_names = [c for c in header if c != target]
    else:
        feature_names = list(schema["features"])
        missing = [c for c in feature_names if c not in header]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

    x_rows, y_rows = [], []
    for row in rows:
        try:
            y = float(row[target])
            x = [float(row[c]) for c in feature_names]
        except (TypeError, ValueError):
            continue
        if np.isnan(y) or any(np.isnan(v) for v in x):
            continue
        x_rows.append(x)
        y_rows.append(y)

    X = np.asarray(x_rows, dtype=float)
    y = np.asarray(y_rows, dtype=float)
    schema["features"] = tuple(feature_names)
    schema["d"] = len(feature_names)
    return X, y, feature_names, schema


def load_xy(filename, target, dataset_name=None, bodyfat_path="anthropometric"):
    """Compatibility wrapper used by older runners.

    If dataset_name is given, the schema loader is used (defaulting to
    anthropometric d=13 for BodyFat). Otherwise every numeric column except
    the target is kept.
    """
    if dataset_name is not None:
        X, y, _, _ = load_dataset(dataset_name, bodyfat_path=bodyfat_path)
        return X, y

    path = DATA / filename
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [c for c in rows[0].keys() if c != target]
    x_rows, y_rows = [], []
    for row in rows:
        try:
            y = float(row[target])
            x = [float(row[c]) for c in names]
        except (TypeError, ValueError):
            continue
        if np.isnan(y) or any(np.isnan(v) for v in x):
            continue
        x_rows.append(x)
        y_rows.append(y)
    return np.asarray(x_rows, dtype=float), np.asarray(y_rows, dtype=float)


def paper_dataset_names():
    return list(PAPER_DATASETS)
