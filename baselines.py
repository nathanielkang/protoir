"""Paper-protocol baseline augmenters and trainers.

Vanilla MLP trains on the inner training rows with no synthetic rows.
Pure convex SMOTER interpolates rare rows with a shared convex weight.
The live SMOTE-R entry point aliases that convex interpolator.
SMOGN uses the same rare seeds and k feature-space neighbours, then a
distance gate that switches to Gaussian jitter at 0.05 times the rare-set
standard deviation.
Calibrated Mixup follows the public nearest-cell notebook: equal-length
target bins, mixup toward a neighbouring bin, and a bin-membership check.
Balanced MSE uses the batch Monte Carlo loss of Ren et al. (2022) on the
same (64, 32) MLP. RankSim and ConR use the published ranking-similarity
and contrastive regularizers on that same MLP.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import NearestNeighbors

from protoir import compute_relevance
from protocol import MLP_BATCH, MLP_HIDDEN, MLP_LR, MLP_MAX_EPOCHS, MLP_PATIENCE, train_mlp_early_stop

SMOTER_K = 5
SMOGN_K = 5
SMOGN_DIST_FRAC = 0.5
RARE_RELEVANCE_QUANTILE = 0.5


def rare_mask(y, quantile=RARE_RELEVANCE_QUANTILE):
    relevance = compute_relevance(y, method="inverse_density")
    cut = np.quantile(relevance, quantile)
    mask = relevance >= cut
    if int(np.sum(mask)) < SMOTER_K + 1:
        order = np.argsort(-relevance)
        mask = np.zeros(len(y), dtype=bool)
        mask[order[: max(SMOTER_K + 1, int(np.ceil(0.25 * len(y))))]] = True
    return mask, relevance


def _safe_k(n, k):
    return max(1, min(int(k), max(1, n - 1)))


def pure_convex_smoter(X, y, n_synthetic, k=SMOTER_K, seed=42):
    """Convex interpolation of rare rows. Features and target share one weight."""
    rng = np.random.default_rng(seed)
    mask, _ = rare_mask(y)
    X_rare = np.asarray(X, dtype=float)[mask]
    y_rare = np.asarray(y, dtype=float)[mask]
    if n_synthetic <= 0 or len(X_rare) == 0:
        return np.zeros((0, X.shape[1])), np.zeros((0,))
    if len(X_rare) == 1:
        return np.repeat(X_rare, n_synthetic, axis=0), np.repeat(y_rare, n_synthetic)
    k_use = _safe_k(len(X_rare), k)
    neighbours = NearestNeighbors(n_neighbors=k_use + 1).fit(X_rare)
    neighbour_ids = neighbours.kneighbors(return_distance=False)[:, 1:]
    base_ids = rng.integers(0, len(X_rare), size=n_synthetic)
    rank_ids = rng.integers(0, k_use, size=n_synthetic)
    partner_ids = neighbour_ids[base_ids, rank_ids]
    gap = rng.random(n_synthetic)
    X_syn = X_rare[base_ids] + gap[:, None] * (X_rare[partner_ids] - X_rare[base_ids])
    y_syn = y_rare[base_ids] + gap * (y_rare[partner_ids] - y_rare[base_ids])
    return X_syn, y_syn


def smoter(X, y, n_synthetic, k=SMOTER_K, seed=42):
    """SMOTE-R: convex interpolation of a rare seed toward one of its k rare neighbours."""
    return pure_convex_smoter(X, y, n_synthetic, k=k, seed=seed)


def smogn(X, y, n_synthetic, k=SMOGN_K, seed=42):
    """SMOGN: SMOTER when the neighbour is close, otherwise Gaussian jitter."""
    rng = np.random.default_rng(seed)
    mask, _ = rare_mask(y)
    X_rare = np.asarray(X, dtype=float)[mask]
    y_rare = np.asarray(y, dtype=float)[mask]
    if n_synthetic <= 0 or len(X_rare) == 0:
        return np.zeros((0, X.shape[1])), np.zeros((0,))
    if len(X_rare) == 1:
        noise = 0.05 * np.std(X, axis=0)
        X_syn = X_rare[0] + rng.normal(0.0, 1.0, size=(n_synthetic, X.shape[1])) * noise
        y_syn = np.repeat(y_rare[0], n_synthetic)
        return X_syn, y_syn
    k_use = _safe_k(len(X_rare), k)
    nn = NearestNeighbors(n_neighbors=k_use + 1).fit(X_rare)
    dist, idx = nn.kneighbors(X_rare)
    dist = dist[:, 1:]
    idx = idx[:, 1:]
    median_dist = float(np.median(dist))
    thresh = SMOGN_DIST_FRAC * median_dist
    X_list = []
    y_list = []
    feat_std = np.std(X_rare, axis=0)
    y_std = float(np.std(y_rare))
    for _ in range(n_synthetic):
        i = int(rng.integers(0, len(X_rare)))
        j_rank = int(rng.integers(0, k_use))
        j = int(idx[i, j_rank])
        if dist[i, j_rank] <= thresh:
            gap = float(rng.random())
            X_list.append(X_rare[i] + gap * (X_rare[j] - X_rare[i]))
            y_list.append(y_rare[i] + gap * (y_rare[j] - y_rare[i]))
        else:
            X_list.append(X_rare[i] + rng.normal(0.0, 1.0, size=X.shape[1]) * (0.05 * feat_std))
            y_list.append(y_rare[i] + float(rng.normal(0.0, 0.05 * y_std)))
    return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=float)


def _equal_length_bins(y, k):
    y = np.asarray(y, dtype=float)
    lo = float(np.min(y))
    hi = float(np.max(y))
    if hi <= lo:
        bins = np.zeros(len(y), dtype=int)
        edges = np.array([lo, hi + 1e-12])
        return bins, edges
    edges = np.linspace(lo, hi, k + 1)
    bins = np.digitize(y, edges[1:-1], right=False)
    bins = np.clip(bins, 0, k - 1)
    return bins, edges


def calibrated_mixup(X, y, n_synthetic=None, seed=42, gamma=1.5):
    """Nearest-cell calibrated mixup from the public Calibrated Mixup notebook.

    Target values are cut into K = floor(sqrt(n)) equal-length bins. Bins
    below the target count 2 * median(bin counts) receive mixup rows formed
    with a neighbour bin. A candidate is kept only when the mixed target
    stays inside the seed bin. gamma scales the synthetic budget.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 2:
        return np.zeros((0, X.shape[1])), np.zeros((0,))
    k = max(2, int(np.sqrt(n)))
    bins, edges = _equal_length_bins(y, k)
    counts = np.bincount(bins, minlength=k)
    occupied = counts[counts > 0]
    mj = int(max(1, np.median(occupied) * 2.0)) if occupied.size else 1
    X_syn = []
    y_syn = []
    occupied_ids = np.where(counts > 0)[0]
    for b in occupied_ids:
        nj = int(counts[b])
        if nj >= mj:
            continue
        members = np.where(bins == b)[0]
        lower = occupied_ids[occupied_ids < b]
        higher = occupied_ids[occupied_ids > b]
        neigh = []
        if lower.size:
            neigh.append(int(lower[-1]))
        if higher.size:
            neigh.append(int(higher[0]))
        if not neigh:
            continue
        lam = 1.0 / (1.0 + np.exp(-0.5 * (mj - nj)))
        budget = int(np.ceil(gamma * (mj - nj)))
        tries = 0
        made = 0
        while made < budget and tries < budget * 20:
            tries += 1
            seed_i = int(rng.choice(members))
            nb = int(rng.choice(neigh))
            partners = np.where(bins == nb)[0]
            if partners.size == 0:
                continue
            partner = int(rng.choice(partners))
            y_new = lam * y[seed_i] + (1.0 - lam) * y[partner]
            lo = edges[b]
            hi = edges[b + 1] if b + 1 < len(edges) else edges[-1]
            if b == k - 1:
                in_bin = lo <= y_new <= hi + 1e-12
            else:
                in_bin = lo <= y_new < hi or (b == 0 and y_new == lo)
            if not in_bin:
                continue
            x_new = lam * X[seed_i] + (1.0 - lam) * X[partner]
            X_syn.append(x_new)
            y_syn.append(y_new)
            made += 1
    if not X_syn:
        return np.zeros((0, X.shape[1])), np.zeros((0,))
    X_syn = np.asarray(X_syn, dtype=float)
    y_syn = np.asarray(y_syn, dtype=float)
    if n_synthetic is not None and len(y_syn) > n_synthetic:
        keep = rng.choice(len(y_syn), size=int(n_synthetic), replace=False)
        X_syn = X_syn[keep]
        y_syn = y_syn[keep]
    # Moment match: keep synthetic rows whose inclusion moves the pooled
    # mean and variance toward the inner-training moments.
    target_mean = float(np.mean(y))
    target_var = float(np.var(y))
    order = rng.permutation(len(y_syn))
    kept_X = []
    kept_y = []
    pooled_y = list(y)
    for idx in order:
        trial = pooled_y + [float(y_syn[idx])]
        mean_gap = abs(float(np.mean(trial)) - target_mean)
        var_gap = abs(float(np.var(trial)) - target_var)
        base_mean_gap = abs(float(np.mean(pooled_y)) - target_mean)
        base_var_gap = abs(float(np.var(pooled_y)) - target_var)
        if mean_gap + var_gap <= base_mean_gap + base_var_gap + 1e-12:
            kept_X.append(X_syn[idx])
            kept_y.append(y_syn[idx])
            pooled_y.append(float(y_syn[idx]))
    if not kept_X:
        return X_syn, y_syn
    return np.asarray(kept_X, dtype=float), np.asarray(kept_y, dtype=float)


def augment_xy(method, X, y, n_synthetic, seed):
    method = str(method).lower()
    if method in {"vanilla", "none"}:
        return np.zeros((0, X.shape[1])), np.zeros((0,))
    if method in {"pure_smoter", "pure_convex_smoter"}:
        return pure_convex_smoter(X, y, n_synthetic, seed=seed)
    if method in {"smoter", "smote-r", "smote_r"}:
        return smoter(X, y, n_synthetic, seed=seed)
    if method == "smogn":
        return smogn(X, y, n_synthetic, seed=seed)
    if method in {"calibrated_mixup", "calmix", "calib_mixup"}:
        return calibrated_mixup(X, y, n_synthetic=None, seed=seed)
    raise ValueError(f"Unknown augmenter: {method}")


def _torch_available():
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def train_torch_mlp(X_train, y_train, X_val, y_val, seed, objective="mae"):
    """Train the paper (64, 32) MLP with a published regression objective."""
    import copy

    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(int(seed))
    device = torch.device("cpu")
    d = X_train.shape[1]

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(d, MLP_HIDDEN[0])
            self.fc2 = nn.Linear(MLP_HIDDEN[0], MLP_HIDDEN[1])
            self.head = nn.Linear(MLP_HIDDEN[1], 1)

        def forward(self, x):
            h = torch.relu(self.fc1(x))
            z = torch.relu(self.fc2(h))
            pred = self.head(z).squeeze(1)
            return pred, z

    net = MLP().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=MLP_LR)
    xt = torch.tensor(X_train, dtype=torch.float32, device=device)
    yt = torch.tensor(y_train, dtype=torch.float32, device=device)
    xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    yv = np.asarray(y_val, dtype=float)
    batch = min(MLP_BATCH, max(1, len(y_train)))
    best_mae = np.inf
    best_state = None
    wait = 0
    n = len(y_train)
    generator = torch.Generator().manual_seed(int(seed) + 17)

    def ranksim_loss(pred, target):
        pred_rank = pred.unsqueeze(0) - pred.unsqueeze(1)
        tgt_rank = target.unsqueeze(0) - target.unsqueeze(1)
        return F.mse_loss(torch.tanh(pred_rank), torch.sign(tgt_rank))

    def conr_loss(z, target, pred):
        label_dist = torch.abs(target[:, None] - target[None, :])
        pred_dist = torch.abs(pred.detach()[:, None] - pred.detach()[None, :])
        positive = label_dist <= 0.1
        positive.fill_diagonal_(False)
        negative = (label_dist > 0.1) & (pred_dist <= 0.1)
        valid = positive.any(1) & negative.any(1)
        if not bool(valid.any()):
            return z.sum() * 0
        logits = F.normalize(z, dim=1) @ F.normalize(z, dim=1).T / 0.07
        denom = torch.logsumexp(
            torch.where(
                positive | negative,
                logits,
                torch.full_like(logits, -torch.inf),
            ),
            dim=1,
        )
        pos_mean = (logits * positive).sum(1) / positive.sum(1).clamp_min(1)
        loss = torch.zeros_like(target)
        loss[valid] = denom[valid] - pos_mean[valid]
        return loss.mean()

    def bmc_loss(pred, target, noise_var=1.0):
        logits = -(pred[:, None] - target[None, :]).square() / (2.0 * noise_var)
        return F.cross_entropy(logits, torch.arange(len(target), device=device)) * 2.0 * noise_var

    for _ in range(MLP_MAX_EPOCHS):
        net.train()
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            xb, yb = xt[idx], yt[idx]
            pred, z = net(xb)
            if objective == "balanced_mse":
                loss = bmc_loss(pred, yb)
            elif objective == "ranksim":
                loss = F.mse_loss(pred, yb) + 1.0 * ranksim_loss(pred, yb)
            elif objective == "conr":
                loss = F.l1_loss(pred, yb) + 0.1 * conr_loss(z, yb, pred)
            else:
                loss = F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_pred = net(xv)[0].cpu().numpy()
        val_mae = float(mean_absolute_error(yv, val_pred))
        if val_mae < best_mae - 1e-12:
            best_mae = val_mae
            best_state = copy.deepcopy(net.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= MLP_PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    class Predictor:
        def predict(self, X):
            with torch.no_grad():
                tx = torch.tensor(np.asarray(X, dtype=np.float32))
                return net(tx)[0].cpu().numpy()

    return Predictor(), best_mae


def train_downstream(method, X_train, y_train, X_val, y_val, seed):
    method = str(method).lower()
    if method in {"balanced_mse", "bal_mse", "ranksim", "conr"}:
        if not _torch_available():
            raise RuntimeError(f"{method} needs torch")
        objective = {
            "balanced_mse": "balanced_mse",
            "bal_mse": "balanced_mse",
            "ranksim": "ranksim",
            "conr": "conr",
        }[method]
        return train_torch_mlp(X_train, y_train, X_val, y_val, seed, objective=objective)
    return train_mlp_early_stop(X_train, y_train, X_val, y_val, seed)
