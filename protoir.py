"""
ProtoIR: Prototype-Guided Statistical Learning for Imbalanced Regression

This implementation accompanies the ProtoIR paper (tabular imbalanced regression).

Key Innovation: Uses relevance-weighted clustering to identify prototypes for
rare target regions, then generates synthetic samples via prototype-guided
interpolation with manifold preservation.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


# ============================================
# RELEVANCE COMPUTATION
# ============================================

def compute_relevance(y, method='inverse_density', epsilon=1e-6, bw_method='silverman'):
    """
    Compute relevance weights for each sample (higher for rare targets).
    
    Parameters:
    -----------
    y : array-like
        Target values
    method : str
        'inverse_density' (recommended) or 'zscore'
    epsilon : float
        Small constant to avoid division by zero
    bw_method : str or float
        Bandwidth rule for gaussian_kde (default: 'silverman', matching the
        automatic normal-reference bandwidth rule)
        
    Returns:
    --------
    relevance : array
        Relevance weight for each sample
    """
    if method == 'zscore':
        mean_y = np.mean(y)
        std_y = np.std(y)
        relevance = np.abs((y - mean_y) / (std_y + epsilon))
    else:  # inverse_density
        from scipy.stats import gaussian_kde
        try:
            kde = gaussian_kde(y, bw_method=bw_method)
            density = kde(y)
            relevance = 1.0 / (density + epsilon)
        except:
            mean_y = np.mean(y)
            std_y = np.std(y)
            relevance = np.abs((y - mean_y) / (std_y + epsilon))
    
    # Normalize to [0, 1]
    relevance = (relevance - relevance.min()) / (relevance.max() - relevance.min() + epsilon)
    
    return relevance


# Eight-benchmark tables use the Hopkins cut of 0.6 (shipped default).
# The calibrated operational cut of 0.73 (Algorithm 1) remains selectable
# via hopkins_cut_value("calibrated") or hopkins_cut_value("method").
HOPKINS_CUT_TABLES = 0.6
HOPKINS_CUT_HISTORICAL = 0.6
HOPKINS_CUT_CALIBRATED = 0.73
HOPKINS_CUT_METHOD = 0.73


def hopkins_cut_value(cut="tables"):
    """Return the named Hopkins cut. Default is the table cut 0.6."""
    if cut in (None, "tables", "default", "historical", 0.6, "0.6"):
        return HOPKINS_CUT_TABLES
    if cut in ("calibrated", "method", 0.73, "0.73"):
        return HOPKINS_CUT_CALIBRATED
    return float(cut)


# ============================================
# HOPKINS STATISTIC (TOPOLOGICAL GUARDRAIL)
# ============================================

def compute_hopkins_statistic(X, n_samples=None, random_state=42):
    """
    Compute Hopkins statistic to assess cluster tendency.
    
    Values near 0.5 indicate random data (no cluster structure).
    The shipped default table cut is 0.6.
    The calibrated operational cut of 0.73 remains available through
    hopkins_cut_value("calibrated").
    
    Parameters:
    -----------
    X : array of shape (n_samples, n_features)
        Feature matrix
    n_samples : int or None
        Number of samples for estimation (default: min(100, n/10))
    random_state : int
        Random seed
        
    Returns:
    --------
    H : float
        Hopkins statistic in [0, 1]
    """
    np.random.seed(random_state)
    n, d = X.shape
    
    if n_samples is None:
        n_samples = min(100, n // 10)
    n_samples = max(5, n_samples)
    
    # Sample points from data
    sample_idx = np.random.choice(n, size=n_samples, replace=False)
    X_sample = X[sample_idx]
    
    # Generate random points in the data space
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    X_random = np.random.uniform(mins, maxs, size=(n_samples, d))
    
    # Compute nearest neighbor distances
    from scipy.spatial import cKDTree
    tree = cKDTree(X)
    
    # Distance from random points to nearest data point
    u_distances, _ = tree.query(X_random, k=1)
    
    # Distance from sample points to nearest OTHER data point
    w_distances, _ = tree.query(X_sample, k=2)  # k=2 because k=1 is the point itself
    w_distances = w_distances[:, 1]
    
    # Hopkins statistic
    H = np.sum(u_distances) / (np.sum(u_distances) + np.sum(w_distances))
    
    return H


# ============================================
# PROTOTYPE SELECTION
# ============================================

def compute_mahalanobis_matrix(X, regularization=1e-6):
    """Compute inverse covariance matrix for Mahalanobis distance."""
    n, d = X.shape
    
    if n < d:
        cov = np.cov(X.T)
        shrinkage = 0.5
        cov = (1 - shrinkage) * cov + shrinkage * np.eye(d) * np.trace(cov) / d
    else:
        cov = np.cov(X.T)
    
    cov = cov + regularization * np.eye(d)
    
    try:
        cov_inv = np.linalg.inv(cov)
    except:
        cov_inv = np.linalg.pinv(cov)
    
    return cov_inv

def gower_feature_distance(X1, X2, categorical_mask, ranges=None):
    """Gower-style feature distance.

    Numeric columns contribute range-normalized absolute differences.
    Declared categorical or ordinal codes contribute a mismatch indicator.
    """
    X1 = np.asarray(X1, dtype=float)
    X2 = np.asarray(X2, dtype=float)
    categorical_mask = np.asarray(categorical_mask, dtype=bool)
    if ranges is None:
        stacked = np.vstack([X1, X2])
        ranges = stacked.max(axis=0) - stacked.min(axis=0)
    ranges = np.asarray(ranges, dtype=float)
    n1, d = X1.shape
    n2 = X2.shape[0]
    dist = np.zeros((n1, n2), dtype=float)
    weight = np.zeros((n1, n2), dtype=float)
    for j in range(d):
        if categorical_mask[j]:
            mismatch = (X1[:, j][:, None] != X2[:, j][None, :]).astype(float)
            dist += mismatch
            weight += 1.0
        else:
            span = ranges[j]
            if span <= 0:
                continue
            dist += np.abs(X1[:, j][:, None] - X2[:, j][None, :]) / span
            weight += 1.0
    weight = np.maximum(weight, 1.0)
    return dist / weight


def compute_joint_distance(
    X1,
    y1,
    X2,
    y2,
    cov_inv,
    lambda_target=1.0,
    feature_metric="numeric",
    categorical_mask=None,
    feature_ranges=None,
):
    """Compute joint distance in feature-target space."""
    if feature_metric == "gower":
        if categorical_mask is None:
            categorical_mask = np.zeros(X1.shape[1], dtype=bool)
        feature_dist = gower_feature_distance(
            X1, X2, categorical_mask, ranges=feature_ranges
        )
    else:
        diag = np.diag(cov_inv)
        X1_scaled = X1 * np.sqrt(np.abs(diag))
        X2_scaled = X2 * np.sqrt(np.abs(diag))
        feature_dist = cdist(X1_scaled, X2_scaled, metric="euclidean")

    y1_reshaped = np.array(y1).reshape(-1, 1)
    y2_reshaped = np.array(y2).reshape(-1, 1)
    target_dist = cdist(y1_reshaped, y2_reshaped, metric="euclidean")

    target_scale = np.std(np.concatenate([y1, y2])) + 1e-10
    target_dist = target_dist / target_scale

    combined = feature_dist + lambda_target * target_dist

    return combined

def relevance_weighted_kmedoids(
    X,
    y,
    relevance,
    K,
    max_iter=100,
    random_state=42,
    feature_metric="numeric",
    categorical_mask=None,
):
    """
    Relevance-weighted k-medoids clustering in joint feature-target space.
    
    Parameters:
    -----------
    X : array of shape (n_samples, n_features)
        Feature matrix
    y : array of shape (n_samples,)
        Target values
    relevance : array of shape (n_samples,)
        Relevance weights (higher for rare targets)
    K : int
        Number of prototypes/clusters
    max_iter : int
        Maximum iterations
    random_state : int
        Random seed
        
    Returns:
    --------
    prototypes : list of dicts with prototype information
    """
    np.random.seed(random_state)
    
    n = len(y)
    cov_inv = compute_mahalanobis_matrix(X)
    feature_ranges = X.max(axis=0) - X.min(axis=0)
    
    # Initialize medoids using weighted sampling
    probs = relevance / relevance.sum()
    medoid_indices = np.random.choice(n, size=K, replace=False, p=probs)
    
    for iteration in range(max_iter):
        X_medoids = X[medoid_indices]
        y_medoids = y[medoid_indices]
        
        distances = compute_joint_distance(
            X,
            y,
            X_medoids,
            y_medoids,
            cov_inv,
            feature_metric=feature_metric,
            categorical_mask=categorical_mask,
            feature_ranges=feature_ranges,
        )
        assignments = np.argmin(distances, axis=1)
        
        new_medoid_indices = medoid_indices.copy()
        
        for k in range(K):
            cluster_mask = assignments == k
            cluster_indices = np.where(cluster_mask)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            cluster_X = X[cluster_indices]
            cluster_y = y[cluster_indices]
            cluster_relevance = relevance[cluster_indices]
            
            within_distances = compute_joint_distance(
                cluster_X,
                cluster_y,
                cluster_X,
                cluster_y,
                cov_inv,
                feature_metric=feature_metric,
                categorical_mask=categorical_mask,
                feature_ranges=feature_ranges,
            )
            
            weighted_sums = (within_distances * cluster_relevance).sum(axis=1)
            best_local_idx = np.argmin(weighted_sums)
            new_medoid_indices[k] = cluster_indices[best_local_idx]
        
        if np.array_equal(medoid_indices, new_medoid_indices):
            break
        
        medoid_indices = new_medoid_indices
    
    # Final assignments
    X_medoids = X[medoid_indices]
    y_medoids = y[medoid_indices]
    distances = compute_joint_distance(
        X,
        y,
        X_medoids,
        y_medoids,
        cov_inv,
        feature_metric=feature_metric,
        categorical_mask=categorical_mask,
        feature_ranges=feature_ranges,
    )
    assignments = np.argmin(distances, axis=1)
    
    # Build prototype list
    prototypes = []
    for k in range(K):
        cluster_indices = np.where(assignments == k)[0]
        prototypes.append({
            'medoid_idx': medoid_indices[k],
            'medoid_X': X[medoid_indices[k]],
            'medoid_y': y[medoid_indices[k]],
            'cluster_indices': cluster_indices,
            'relevance': relevance[medoid_indices[k]],
        })
    
    return prototypes


# ============================================
# PROTOTYPE-GUIDED GENERATION
# ============================================

def compute_local_pca(X, n_components=None):
    """Compute local PCA for manifold projection."""
    n, d = X.shape
    
    if n_components is None:
        n_components = min(d - 1, 5)
    
    n_components = max(1, min(n_components, n - 1, d))
    
    pca = PCA(n_components=n_components)
    pca.fit(X)
    
    return pca

def project_onto_manifold(x, prototype_x, pca):
    """Project a point onto the local cluster subspace (Eq. manifold_proj).

    Computes x_bar + V V^T (x - x_bar), where x_bar = pca.mean_ is the cluster
    centroid and V spans the top d_proj local principal components. The
    ``prototype_x`` parameter is retained for call-signature compatibility.
    """
    del prototype_x
    coords = pca.transform(np.asarray(x, dtype=float).reshape(1, -1))
    x_projected = pca.inverse_transform(coords).ravel()
    return x_projected

def prototype_guided_interpolation(prototype, X, y, relevance, n_synthetic,
                                    beta=2.0, gamma=1.0, theta=0.8, random_state=42):
    """
    Generate synthetic samples via prototype-guided interpolation with adaptive projection.
    
    Parameters:
    -----------
    prototype : dict
        Prototype information
    X, y, relevance : arrays
        Full dataset
    n_synthetic : int
        Number of synthetic samples to generate
    beta : float
        Beta distribution parameter (higher = closer to prototype)
    gamma : float
        Locality parameter for neighbor selection
    theta : float
        Linearity threshold for manifold projection
    random_state : int
        Random seed
        
    Returns:
    --------
    X_synthetic, y_synthetic : arrays
    """
    np.random.seed(random_state)
    
    medoid_X = prototype['medoid_X']
    medoid_y = prototype['medoid_y']
    cluster_indices = prototype['cluster_indices']
    
    if len(cluster_indices) < 2:
        return np.array([]).reshape(0, X.shape[1]), np.array([])
    
    X_cluster = X[cluster_indices]
    y_cluster = y[cluster_indices]

    # Manuscript: d_proj = min(d-1, 5). Skip projection when the cluster
    # is smaller than 2 * d_proj. The score is the variance in those components.
    d = X.shape[1]
    d_proj = min(d - 1, 5)
    pca = None
    linearity_score = 0.0
    if d_proj >= 1 and len(cluster_indices) >= 2 * d_proj:
        pca = compute_local_pca(X_cluster, n_components=d_proj)
        linearity_score = float(np.sum(pca.explained_variance_ratio_))
    
    # Compute neighbor weights
    distances = np.linalg.norm(X_cluster - medoid_X, axis=1) + 1e-10
    weights = np.exp(-gamma * distances)
    weights = weights / weights.sum()
    
    X_synthetic_list = []
    y_synthetic_list = []
    
    for _ in range(n_synthetic):
        alpha = np.random.beta(beta, beta)
        
        neighbor_idx = np.random.choice(len(cluster_indices), p=weights)
        neighbor_X = X_cluster[neighbor_idx]
        neighbor_y = y_cluster[neighbor_idx]
        
        x_syn = medoid_X + alpha * (neighbor_X - medoid_X)
        y_syn = medoid_y + alpha * (neighbor_y - medoid_y)
        
        # Adaptive projection: only if linearity is high
        if pca is not None and linearity_score >= theta:
            x_syn = project_onto_manifold(x_syn, medoid_X, pca)
        
        X_synthetic_list.append(x_syn)
        y_synthetic_list.append(y_syn)
    
    return np.array(X_synthetic_list), np.array(y_synthetic_list)


# ============================================
# MAIN PROTOIR CLASS
# ============================================

class ProtoIR:
    """
    ProtoIR: Prototype-based statistical learning for imbalanced regression.
    
    Identifies prototypes for rare target regions through relevance-weighted 
    clustering, then generates synthetic samples via prototype-guided
    interpolation with adaptive manifold preservation.
    
    Parameters:
    -----------
    n_prototypes : int, default=10
        Number of prototypes to select.
        Recommended: Use Silhouette score or set K ??[8, 15].
    relevance_threshold : float, default=0.5
        Quantile threshold for identifying rare prototypes.
    synthetic_per_prototype : int, default=10
        Number of synthetic samples per rare prototype.
    beta : float, default=2.0
        Beta distribution parameter for interpolation.
        Higher values concentrate samples closer to prototypes.
    gamma : float, default=1.0
        Locality parameter for neighbor selection.
    theta : float, default=0.8
        Linearity threshold for adaptive manifold projection.
    hopkins_threshold : float, default=0.6
        Minimum Hopkins statistic for applying ProtoIR (default 0.6;
        pass 0.73 for the calibrated operational threshold).
        If below threshold, falls back to simple augmentation.
    random_state : int, default=42
        Random seed for reproducibility.
    
    Attributes:
    -----------
    prototypes_ : list
        Learned prototypes after fitting.
    hopkins_statistic_ : float
        Hopkins statistic of the data.
    
    Example:
    --------
    >>> protoir = ProtoIR(n_prototypes=10, beta=2.0, gamma=1.0)
    >>> X_aug, y_aug = protoir.fit_transform(X_train, y_train)
    >>> model.fit(X_aug, y_aug)
    """
    
    def __init__(self, n_prototypes=10, relevance_threshold=0.5,
                 synthetic_per_prototype=10, beta=2.0, gamma=1.0, theta=0.8,
                 hopkins_threshold=0.6, random_state=42,
                 feature_metric="numeric", categorical_mask=None):
        self.n_prototypes = n_prototypes
        self.relevance_threshold = relevance_threshold
        self.synthetic_per_prototype = synthetic_per_prototype
        self.beta = beta
        self.gamma = gamma
        self.theta = theta
        self.hopkins_threshold = hopkins_threshold
        self.random_state = random_state
        self.feature_metric = feature_metric
        self.categorical_mask = categorical_mask
        
        self.prototypes_ = None
        self.relevance_ = None
        self.hopkins_statistic_ = None
        self.branch_ = None
        self.medoid_indices_ = None
        self.synthetic_X_ = None
        self.synthetic_y_ = None
    
    def fit_transform(self, X, y, snap_fn=None):
        """
        Fit the prototype model and generate augmented dataset.
        
        Parameters:
        -----------
        X : array of shape (n_samples, n_features)
            Feature matrix
        y : array of shape (n_samples,)
            Target values
            
        Returns:
        --------
        X_aug : array
            Augmented feature matrix
        y_aug : array
            Augmented target values
        """
        np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        
        # Relevance first, then the Hopkins gate, matching Algorithm 1.
        bw_method = getattr(self, "_bw_method", "silverman")
        self.relevance_ = compute_relevance(y, method='inverse_density', bw_method=bw_method)
        self.hopkins_statistic_ = compute_hopkins_statistic(X, random_state=self.random_state)
        
        if self.hopkins_statistic_ < self.hopkins_threshold:
            print(f"Warning: Hopkins statistic ({self.hopkins_statistic_:.3f}) below threshold "
                  f"({self.hopkins_threshold}). Using simple augmentation.")
            self.branch_ = "noise"
            self.prototypes_ = None
            self.medoid_indices_ = np.array([], dtype=int)
            X_aug, y_aug = self._simple_augmentation(X, y)
            return self._finalize_augmentation(X, y, X_aug, y_aug, snap_fn)
        
        # Manuscript fixes K. Do not shrink it with the sample size.
        K = self.n_prototypes
        if n_samples < K:
            raise ValueError(
                f"ProtoIR requires n >= K ({K}); this fold has {n_samples} rows."
            )
        
        # Select prototypes
        self.branch_ = "prototype"
        self.prototypes_ = relevance_weighted_kmedoids(
            X, y, self.relevance_, K,
            max_iter=100, random_state=self.random_state,
            feature_metric=self.feature_metric,
            categorical_mask=self.categorical_mask,
        )
        self.medoid_indices_ = np.array(
            [p["medoid_idx"] for p in self.prototypes_], dtype=int
        )
        
        # Identify rare prototypes
        relevance_threshold_value = np.percentile(
            self.relevance_, (1 - self.relevance_threshold) * 100
        )
        
        rare_prototypes = [
            p for p in self.prototypes_ 
            if p['relevance'] > relevance_threshold_value
        ]
        
        # Generate synthetic samples
        all_synthetic_X = []
        all_synthetic_y = []
        
        for i, prototype in enumerate(rare_prototypes):
            cluster_size = len(prototype['cluster_indices'])
            n_syn = min(self.synthetic_per_prototype, cluster_size * 2)
            
            if n_syn > 0 and cluster_size >= 2:
                X_syn, y_syn = prototype_guided_interpolation(
                    prototype, X, y, self.relevance_, n_syn,
                    beta=self.beta, gamma=self.gamma, theta=self.theta,
                    random_state=self.random_state + i
                )
                
                if len(X_syn) > 0:
                    all_synthetic_X.append(X_syn)
                    all_synthetic_y.append(y_syn)
        
        # Combine original and synthetic data
        if len(all_synthetic_X) > 0:
            X_synthetic_all = np.vstack(all_synthetic_X)
            y_synthetic_all = np.concatenate(all_synthetic_y)
            
            X_aug = np.vstack([X, X_synthetic_all])
            y_aug = np.concatenate([y, y_synthetic_all])
        else:
            X_aug, y_aug = X, y
        
        return self._finalize_augmentation(X, y, X_aug, y_aug, snap_fn)

    def _finalize_augmentation(self, X, y, X_aug, y_aug, snap_fn=None):
        n = len(y)
        if len(X_aug) > n:
            X_syn = np.asarray(X_aug[n:], dtype=float)
            y_syn = np.asarray(y_aug[n:], dtype=float)
            if snap_fn is not None and len(X_syn) > 0:
                X_syn = np.asarray(snap_fn(X_syn), dtype=float)
                X_aug = np.vstack([X, X_syn])
                y_aug = np.concatenate([y, y_syn])
            self.synthetic_X_ = X_syn
            self.synthetic_y_ = y_syn
        else:
            self.synthetic_X_ = np.zeros((0, X.shape[1]))
            self.synthetic_y_ = np.zeros((0,))
        return X_aug, y_aug
    
    def _prototype_row_budget(self, X, y, relevance):
        """Row count the prototype branch would add, used as the fallback budget."""
        n_samples = X.shape[0]
        K = self.n_prototypes
        if n_samples < K:
            return 0
        prototypes = relevance_weighted_kmedoids(
            X, y, relevance, K,
            max_iter=100, random_state=self.random_state,
            feature_metric=self.feature_metric,
            categorical_mask=self.categorical_mask,
        )
        relevance_threshold_value = np.percentile(
            relevance, (1 - self.relevance_threshold) * 100
        )
        total = 0
        for prototype in prototypes:
            if prototype['relevance'] <= relevance_threshold_value:
                continue
            cluster_size = len(prototype['cluster_indices'])
            if cluster_size >= 2:
                total += min(self.synthetic_per_prototype, cluster_size * 2)
        return total

    def _simple_augmentation(self, X, y):
        """Feature-only Gaussian jitter on the density-quartile rare set.

        Noise fallback: scale 0.05 times the
        training-fold feature standard deviation, target unchanged, and the
        same synthetic-row budget as the prototype branch.
        """
        relevance = self.relevance_
        if relevance is None:
            relevance = compute_relevance(y, method='inverse_density')
            self.relevance_ = relevance
        # Lowest quartile of target density. Relevance is inverse density,
        # so this is the upper quartile of relevance.
        density_cut = np.percentile(relevance, 75)
        rare_mask = relevance > density_cut
        X_rare = X[rare_mask]
        y_rare = y[rare_mask]
        
        if len(X_rare) == 0:
            return X, y
        
        n_synthetic = self._prototype_row_budget(X, y, relevance)
        if n_synthetic <= 0:
            return X, y
        indices = np.random.choice(len(X_rare), size=n_synthetic, replace=True)
        
        noise_scale = 0.05 * X.std(axis=0)
        X_synthetic = X_rare[indices] + np.random.randn(n_synthetic, X.shape[1]) * noise_scale
        y_synthetic = y_rare[indices].copy()
        
        X_aug = np.vstack([X, X_synthetic])
        y_aug = np.concatenate([y, y_synthetic])
        
        return X_aug, y_aug
    
    def get_prototypes(self):
        """Get the learned prototypes."""
        return self.prototypes_



# ============================================
# CONFIG / SMOKE DEMO
# ============================================

_PROTOIR_INIT_KEYS = (
    "n_prototypes",
    "relevance_threshold",
    "synthetic_per_prototype",
    "beta",
    "gamma",
    "theta",
    "hopkins_threshold",
    "random_state",
)


def load_config(config_path=None):
    """Load JSON hyperparameter config (default: configs/default.json next to this file)."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent
    path = Path(config_path) if config_path else root / "configs" / "default.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f), path


def log_config(cfg, config_path=None):
    """Print hyperparameters and random seed to stdout."""
    print("=== ProtoIR hyperparameters ===")
    if config_path is not None:
        print(f"config_path: {config_path}")
    for key in sorted(cfg.keys()):
        print(f"  {key}: {cfg[key]}")
    print(f"random_state (seed): {cfg.get('random_state', 42)}")
    print("=============================")


def protoir_kwargs_from_config(cfg):
    return {k: cfg[k] for k in _PROTOIR_INIT_KEYS if k in cfg}


def run_smoke_demo(config_path=None):
    """Synthetic smoke demo with optional JSON config and stdout logging."""
    from sklearn.datasets import make_regression
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error

    cfg, path = load_config(config_path)
    log_config(cfg, path)

    X, y = make_regression(n_samples=500, n_features=10, noise=10, random_state=42)
    mask = (y > np.percentile(y, 30)) | (y < np.percentile(y, 10))
    X_imb, y_imb = X[mask], y[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X_imb, y_imb, test_size=0.3, random_state=42
    )

    protoir = ProtoIR(**protoir_kwargs_from_config(cfg))
    X_aug, y_aug = protoir.fit_transform(X_train, y_train)

    print(f"Hopkins statistic: {protoir.hopkins_statistic_:.3f}")
    print(f"Original training size: {len(y_train)}")
    print(f"Augmented training size: {len(y_aug)}")

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    mae_vanilla = mean_absolute_error(y_test, model.predict(X_test))

    model.fit(X_aug, y_aug)
    mae_aug = mean_absolute_error(y_test, model.predict(X_test))

    print(f"\nVanilla MAE: {mae_vanilla:.4f}")
    print(f"ProtoIR MAE: {mae_aug:.4f}")
    if mae_vanilla > 0:
        print(f"Improvement: {(mae_vanilla - mae_aug) / mae_vanilla * 100:.2f}%")


# ============================================
# EXAMPLE USAGE
# ============================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='ProtoIR synthetic smoke demo')
    parser.add_argument(
        '--config',
        default=None,
        help='Path to JSON config (default: configs/default.json when flag omitted uses defaults in demo)',
    )
    args = parser.parse_args()
    run_smoke_demo(args.config)
