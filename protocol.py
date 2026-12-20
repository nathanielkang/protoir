"""Paper-protocol fold: inner split before any data-dependent fit.

Order on each outer training fold:
  1. separate an inner validation split
  2. fit feature standardization and target min-max on inner training rows
  3. fit KDE, Hopkins, silhouette, medoids, and local PCA on those rows
  4. generate synthetic rows from inner training rows only
  5. snap marked fields after generation
  6. train the MLP on the augmented inner training rows
  7. early-stop on the held-out validation split only

Validation and test rows are never augmented and never enter KDE, Hopkins,
medoids, or synthesis. This module is the callable protocol. It is not
executed by import.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from protoir import (
    HOPKINS_CUT_CALIBRATED,
    HOPKINS_CUT_HISTORICAL,
    HOPKINS_CUT_METHOD,
    HOPKINS_CUT_TABLES,
    ProtoIR,
    hopkins_cut_value,
)
from loaders import snap_ames_one_hot
from schema import snap_feature_matrix

INNER_VAL_FRACTION = 0.1
MLP_HIDDEN = (64, 32)
MLP_LR = 1e-3
MLP_BATCH = 64
MLP_MAX_EPOCHS = 200
MLP_PATIENCE = 50
TIE_RULE = "tie_aware"


def quantile_bins(y, n_bins=5):
    y = np.asarray(y, dtype=float)
    if len(y) < n_bins:
        return np.zeros(len(y), dtype=int)
    ranks = np.argsort(np.argsort(y, kind="mergesort"), kind="mergesort")
    edges = np.linspace(0, len(y), n_bins + 1)
    bins = np.digitize(ranks, edges[1:-1], right=False)
    return bins.astype(int)


def inner_validation_split(X, y, row_index, val_fraction=INNER_VAL_FRACTION, seed=42):
    """Hold out validation rows before any scaler, KDE, or augmenter fit."""
    bins = quantile_bins(y)
    stratify = bins if len(np.unique(bins)) > 1 and np.min(np.bincount(bins)) >= 2 else None
    idx = np.arange(len(y))
    try:
        tr, va = train_test_split(
            idx,
            test_size=val_fraction,
            random_state=seed,
            stratify=stratify,
        )
    except ValueError:
        tr, va = train_test_split(
            idx,
            test_size=val_fraction,
            random_state=seed,
            stratify=None,
        )
    return {
        "X_inner": X[tr],
        "y_inner": y[tr],
        "idx_inner": np.asarray(row_index)[tr],
        "X_val": X[va],
        "y_val": y[va],
        "idx_val": np.asarray(row_index)[va],
    }


def _restore_mlp_weights(mlp, coefs, intercepts):
    mlp.coefs_ = [c.copy() for c in coefs]
    mlp.intercepts_ = [b.copy() for b in intercepts]


def train_mlp_early_stop(X_train, y_train, X_val, y_val, seed):
    """Train the MLP on inner training rows; monitor only the held-out split."""
    mlp = MLPRegressor(
        hidden_layer_sizes=MLP_HIDDEN,
        activation="relu",
        solver="adam",
        learning_rate_init=MLP_LR,
        batch_size=min(MLP_BATCH, max(1, len(y_train))),
        max_iter=1,
        warm_start=True,
        early_stopping=False,
        random_state=seed,
    )
    best_mae = np.inf
    best_coefs = None
    best_intercepts = None
    wait = 0
    for _ in range(MLP_MAX_EPOCHS):
        mlp.partial_fit(X_train, y_train)
        val_mae = float(mean_absolute_error(y_val, mlp.predict(X_val)))
        if val_mae < best_mae - 1e-12:
            best_mae = val_mae
            best_coefs = [c.copy() for c in mlp.coefs_]
            best_intercepts = [b.copy() for b in mlp.intercepts_]
            wait = 0
        else:
            wait += 1
            if wait >= MLP_PATIENCE:
                break
    if best_coefs is not None:
        _restore_mlp_weights(mlp, best_coefs, best_intercepts)
    return mlp, best_mae


def region_indicators(y, q25, q75, tie_rule=TIE_RULE):
    y = np.asarray(y, dtype=float)
    if tie_rule == "ties_to_center":
        lower = y < q25
        upper = y > q75
    else:
        lower = y <= q25
        upper = y >= q75
    center = ~(lower | upper)
    return lower, upper, center


def _silhouette_on_inner(X_inner_std, proto):
    prototypes = proto.get_prototypes()
    if not prototypes:
        return None
    labels = np.full(X_inner_std.shape[0], -1, dtype=int)
    for k, proto_k in enumerate(prototypes):
        labels[np.asarray(proto_k["cluster_indices"], dtype=int)] = k
    if np.any(labels < 0) or len(np.unique(labels)) < 2:
        return None
    try:
        return float(silhouette_score(X_inner_std, labels))
    except ValueError:
        return None


def _snap_synthetic_standardized(X_syn_std, scaler_x, feature_names, schema):
    if X_syn_std is None or len(X_syn_std) == 0:
        return X_syn_std, False
    has_one_hot = bool(schema.get("one_hot_groups"))
    if not schema.get("snap") and not has_one_hot:
        return X_syn_std, False
    X_orig = scaler_x.inverse_transform(X_syn_std)
    X_snap = snap_feature_matrix(X_orig, feature_names, schema)
    if has_one_hot:
        X_snap = snap_ames_one_hot(X_snap, schema)
    return scaler_x.transform(X_snap), True


def run_outer_fold(
    X_train,
    y_train,
    X_test,
    y_test,
    idx_train,
    idx_test,
    feature_names,
    schema,
    seed,
    hopkins_cut="tables",
    n_prototypes=10,
    feature_metric="numeric",
    categorical_mask=None,
    bw_method="silverman",
):
    """Execute one outer fold under the leakage-controlled protocol."""
    split = inner_validation_split(X_train, y_train, idx_train, seed=seed)
    scaler_x = StandardScaler().fit(split["X_inner"])
    scaler_y = MinMaxScaler().fit(split["y_inner"].reshape(-1, 1))

    X_inner = scaler_x.transform(split["X_inner"])
    X_val = scaler_x.transform(split["X_val"])
    X_te = scaler_x.transform(X_test)
    y_inner = scaler_y.transform(split["y_inner"].reshape(-1, 1)).ravel()
    y_val = scaler_y.transform(split["y_val"].reshape(-1, 1)).ravel()
    y_te_minmax = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    cut = hopkins_cut_value(hopkins_cut)
    proto = ProtoIR(
        n_prototypes=n_prototypes,
        hopkins_threshold=cut,
        random_state=seed,
        feature_metric=feature_metric,
        categorical_mask=categorical_mask,
    )
    if bw_method != "silverman":
        proto._bw_method = bw_method
    X_aug, y_aug = proto.fit_transform(X_inner, y_inner)

    n_inner = len(y_inner)
    X_syn = X_aug[n_inner:] if len(X_aug) > n_inner else np.zeros((0, X_inner.shape[1]))
    y_syn = y_aug[n_inner:] if len(y_aug) > n_inner else np.zeros((0,))
    X_syn, snapped = _snap_synthetic_standardized(
        X_syn, scaler_x, feature_names, schema
    )
    if len(X_syn) > 0:
        X_aug = np.vstack([X_inner, X_syn])
        y_aug = np.concatenate([y_inner, y_syn])
    else:
        X_aug, y_aug = X_inner, y_inner

    proto.synthetic_X_ = X_syn
    proto.synthetic_y_ = y_syn

    mlp, val_mae = train_mlp_early_stop(X_aug, y_aug, X_val, y_val, seed)
    pred_te_minmax = mlp.predict(X_te)
    pred_te = scaler_y.inverse_transform(pred_te_minmax.reshape(-1, 1)).ravel()

    mae_original = float(np.mean(np.abs(pred_te - y_test)))
    mae_transformed = float(np.mean(np.abs(pred_te_minmax - y_te_minmax)))

    q25 = float(np.percentile(split["y_inner"], 25))
    q75 = float(np.percentile(split["y_inner"], 75))
    lower, upper, center = region_indicators(y_test, q25, q75)

    silhouette = _silhouette_on_inner(X_inner, proto)
    medoid_rows = []
    if proto.prototypes_:
        for k, item in enumerate(proto.prototypes_):
            inner_idx = int(item["medoid_idx"])
            medoid_rows.append(
                {
                    "prototype": k,
                    "medoid_inner_index": inner_idx,
                    "medoid_row_index": int(split["idx_inner"][inner_idx]),
                    "relevance": float(item["relevance"]),
                    "cluster_size": int(len(item["cluster_indices"])),
                }
            )

    return {
        "hopkins": float(proto.hopkins_statistic_),
        "hopkins_cut": cut,
        "branch": proto.branch_,
        "n_inner": int(n_inner),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "n_synthetic": int(len(y_syn)),
        "mae_original": mae_original,
        "mae_transformed": mae_transformed,
        "report_scale": schema.get("report_scale", "original"),
        "val_mae_minmax": float(val_mae),
        "silhouette": silhouette,
        "idx_test": np.asarray(idx_test),
        "y_test": np.asarray(y_test, dtype=float),
        "pred_test": pred_te,
        "y_test_minmax": y_te_minmax,
        "pred_test_minmax": pred_te_minmax,
        "q25": q25,
        "q75": q75,
        "in_lower_25": lower,
        "in_upper_25": upper,
        "in_center_50": center,
        "medoid_rows": medoid_rows,
        "synthetic_X_original": (
            scaler_x.inverse_transform(X_syn) if len(X_syn) else np.zeros((0, X_inner.shape[1]))
        ),
        "synthetic_y_minmax": y_syn,
        "snapped": snapped,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
        "proto": proto,
    }


def reported_mae(fold_result, schema):
    """Default report is original units after inverse min-max.

    Forest also keeps the transformed-scale MAE.
    """
    original = fold_result["mae_original"]
    transformed = fold_result["mae_transformed"]
    if schema.get("also_emit_transformed_mae"):
        return {
            "mae_original": original,
            "mae_transformed": transformed,
            "reported": transformed,
            "report_scale": "transformed",
        }
    return {
        "mae_original": original,
        "mae_transformed": transformed,
        "reported": original,
        "report_scale": "original",
    }


# Re-export cuts so runners can name either the table cut (0.6) or calibrated cut (0.73).
TABLES_CUT = HOPKINS_CUT_TABLES
CALIBRATED_CUT = HOPKINS_CUT_CALIBRATED
METHOD_CUT = HOPKINS_CUT_METHOD
HISTORICAL_CUT = HOPKINS_CUT_HISTORICAL
