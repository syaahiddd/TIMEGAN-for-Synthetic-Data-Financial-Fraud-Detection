"""
Evaluation metrics for synthetic financial time-series.

1. Fidelity (visual):     PCA (fit on real data only) and t-SNE overlap plots
2. Fidelity (statistical): per-feature KS statistics, autocorrelation (ACF) distance,
                          cross-feature correlation distance
3. Temporal realism:      post-hoc GRU discriminative score (non-overlapping windows, seeds)
4. Privacy:               Distance to Closest Record (DCR) against the FULL training set,
                          with a real-holdout baseline

All functions take windows of shape (N, T, D). DCR is empirical evidence about
memorisation, not a privacy guarantee.
"""

import warnings
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

try:  # torch is only needed for the discriminative score
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only on machines without torch
    _HAS_TORCH = False


def _flat(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float32).reshape(len(a), -1)


def _subsample(a: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(a) <= n:
        return a
    return a[rng.choice(len(a), size=n, replace=False)]


# -------------------------------------------------------------------------
# 1. Fidelity: PCA & t-SNE
# -------------------------------------------------------------------------

def evaluate_distribution_overlap(
    real_data: np.ndarray,
    synth_data: np.ndarray,
    n_samples: int = 1000,
    save_path: Optional[str] = None,
    seed: int = 0,
    real_labels: Optional[np.ndarray] = None,
    synth_labels: Optional[np.ndarray] = None,
    n_fraud: int = 300,
) -> Dict[str, float]:
    """
    PCA (fitted on real data only, synthetic projected onto it) and t-SNE (joint) plots.

    If labels are given, ``n_samples`` normal windows plus up to ``n_fraud`` fraud windows are
    drawn from each of real and synthetic data, and fraud windows are drawn as crosses, so
    class-conditional generation can be inspected.
    """
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)

    def _pick(data, labels):
        if labels is None:
            idx = rng.choice(len(data), size=min(n_samples, len(data)), replace=False)
            return data[idx], np.zeros(len(idx), dtype=int)
        labels = np.asarray(labels).astype(int)
        neg, pos = np.where(labels == 0)[0], np.where(labels == 1)[0]
        i_neg = rng.choice(neg, size=min(n_samples, len(neg)), replace=False)
        i_pos = rng.choice(pos, size=min(n_fraud, len(pos)), replace=False) if len(pos) else pos
        idx = np.concatenate([i_neg, i_pos])
        return data[idx], labels[idx]

    real, real_y = _pick(real_data, real_labels)
    synth, synth_y = _pick(synth_data, synth_labels)
    real_flat, synth_flat = _flat(real), _flat(synth)

    pca = PCA(n_components=2, random_state=seed).fit(real_flat)
    p_real, p_synth = pca.transform(real_flat), pca.transform(synth_flat)

    combined = np.vstack([real_flat, synth_flat])
    perplexity = min(30, max(5, (len(combined) - 1) // 3))
    t_all = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(combined)
    t_real, t_synth = t_all[: len(real_flat)], t_all[len(real_flat):]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (a_real, a_synth), title in (
        (axes[0], (p_real, p_synth),
         f"PCA fitted on real data (explained var: {pca.explained_variance_ratio_.sum():.1%})"),
        (axes[1], (t_real, t_synth), "t-SNE (joint embedding)"),
    ):
        for pts, ys, color, name in ((a_real, real_y, "royalblue", "Real"), (a_synth, synth_y, "crimson", "Synthetic")):
            ax.scatter(pts[ys == 0, 0], pts[ys == 0, 1], c=color, alpha=0.3, s=12, label=f"{name}")
            if (ys == 1).any():
                ax.scatter(pts[ys == 1, 0], pts[ys == 1, 1], c=color, marker="x", s=36, label=f"{name} fraud")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
    axes[0].set_xlabel("PC 1"); axes[0].set_ylabel("PC 2")
    axes[1].set_xlabel("Dim 1"); axes[1].set_ylabel("Dim 2")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
        print(f"Distribution plot saved to: {save_path}")
    plt.close(fig)
    return {"pca_explained_variance": float(pca.explained_variance_ratio_.sum())}


# -------------------------------------------------------------------------
# 2. Fidelity: statistical checks
# -------------------------------------------------------------------------

def ks_feature_scores(
    real_data: np.ndarray, synth_data: np.ndarray, max_samples: int = 50000, seed: int = 0
) -> Dict[str, object]:
    """Two-sample KS statistic per feature, pooling values over time. 0 = identical marginals."""
    rng = np.random.default_rng(seed)
    d = real_data.shape[2]
    r = _subsample(np.asarray(real_data).reshape(-1, d), max_samples, rng)
    s = _subsample(np.asarray(synth_data).reshape(-1, d), max_samples, rng)
    stats = np.array([ks_2samp(r[:, j], s[:, j]).statistic for j in range(d)])
    return {"ks_mean": float(stats.mean()), "ks_max": float(stats.max()), "per_feature": stats}


def _mean_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Per-window autocorrelation at lags 1..max_lag averaged over windows -> (max_lag, D)."""
    xc = x - x.mean(axis=1, keepdims=True)
    denom = (xc ** 2).sum(axis=1)  # (N, D)
    rows = []
    for k in range(1, max_lag + 1):
        num = (xc[:, :-k] * xc[:, k:]).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = num / denom
        r[denom < 1e-12] = np.nan  # constant window: autocorrelation undefined
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            rows.append(np.nanmean(r, axis=0))
    return np.stack(rows)


def acf_distance(
    real_data: np.ndarray, synth_data: np.ndarray, max_lag: int = 10,
    max_windows: int = 20000, seed: int = 0,
) -> float:
    """Mean absolute difference between real and synthetic mean ACF over lags and features."""
    rng = np.random.default_rng(seed)
    max_lag = min(max_lag, real_data.shape[1] - 2)
    a = _mean_acf(_subsample(np.asarray(real_data, dtype=np.float64), max_windows, rng), max_lag)
    b = _mean_acf(_subsample(np.asarray(synth_data, dtype=np.float64), max_windows, rng), max_lag)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return float(np.nanmean(np.abs(a - b)))  # NaN if the ACF is undefined everywhere


def cross_correlation_distance(
    real_data: np.ndarray, synth_data: np.ndarray, max_samples: int = 100000, seed: int = 0
) -> float:
    """Mean absolute difference between the real and synthetic feature-correlation matrices."""
    rng = np.random.default_rng(seed)
    d = real_data.shape[2]

    def _corr(a):
        flat = _subsample(np.asarray(a, dtype=np.float64).reshape(-1, d), max_samples, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            c = np.corrcoef(flat, rowvar=False)
        return np.nan_to_num(c, nan=0.0)

    diff = np.abs(_corr(real_data) - _corr(synth_data))
    return float(diff[np.triu_indices(d, k=1)].mean())


# -------------------------------------------------------------------------
# 3. Temporal realism: post-hoc discriminative score
# -------------------------------------------------------------------------

if _HAS_TORCH:

    class PostHocDiscriminator(nn.Module):
        """Auxiliary classifier to measure how distinguishable synthetic data is."""

        def __init__(self, input_dim: int, hidden_dim: int = 32):
            super().__init__()
            self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True)
            self.fc = nn.Linear(hidden_dim, 1)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, _ = self.gru(x)
            return self.fc(out[:, -1, :])


def compute_discriminative_score(
    real_data: np.ndarray,
    synth_data: np.ndarray,
    epochs: int = 15,
    batch_size: int = 128,
    device: Optional["torch.device"] = None,
    seeds: Sequence[int] = (0,),
    real_stride: int = 1,
    max_samples: int = 20000,
) -> Dict[str, object]:
    """
    Train a GRU to tell real (0) from synthetic (1); score = |test accuracy - 0.5|
    (0 = indistinguishable, 0.5 = perfectly separable).

    ``real_stride``: if the real windows overlap (stride 1), pass ``real_stride=seq_len`` so the
    classifier is trained and tested on non-overlapping real windows; otherwise neighbouring
    near-identical windows land in both train and test and inflate the score.
    """
    if not _HAS_TORCH:
        raise ImportError("compute_discriminative_score requires PyTorch")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real = np.asarray(real_data, dtype=np.float32)[::real_stride]
    synth = np.asarray(synth_data, dtype=np.float32)
    scores, accuracies = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        n = min(len(real), len(synth), max_samples)
        r = real[rng.choice(len(real), size=n, replace=False)]
        s = synth[rng.choice(len(synth), size=n, replace=False)]
        x = np.concatenate([r, s])
        y = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.float32)
        order = rng.permutation(len(x))
        split = int(0.8 * len(x))
        tr, te = order[:split], order[split:]

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x[tr]), torch.from_numpy(y[tr])),
            batch_size=batch_size, shuffle=True,
        )
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(x[te]), torch.from_numpy(y[te])), batch_size=batch_size
        )
        model = PostHocDiscriminator(input_dim=x.shape[2]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(epochs):
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device).unsqueeze(1)
                opt.zero_grad()
                crit(model(bx), by).backward()
                opt.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(device), by.to(device).unsqueeze(1)
                correct += ((torch.sigmoid(model(bx)) >= 0.5).float() == by).sum().item()
                total += by.size(0)
        acc = correct / total
        accuracies.append(acc)
        scores.append(abs(acc - 0.5))

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "accuracy_mean": float(np.mean(accuracies)),
        "scores": [float(v) for v in scores],
    }


# -------------------------------------------------------------------------
# 4. Privacy: Distance to Closest Record (DCR)
# -------------------------------------------------------------------------

def _nn_distance(reference: np.ndarray, queries: np.ndarray) -> np.ndarray:
    nn_index = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1).fit(reference)
    return nn_index.kneighbors(queries, return_distance=True)[0].ravel()


def compute_dcr_metrics(
    train_data: np.ndarray,
    synth_data: np.ndarray,
    test_data: np.ndarray,
    n_query: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Distance to Closest Record, computed against the FULL training set.

    * ``dcr_synth_*``: distance from synthetic windows to their nearest real training window.
    * ``dcr_holdout_*``: baseline, the same distance for genuinely new real windows (test set).
      This is what "not memorised" looks like for this dataset.
    * ``dcr_ratio`` = mean synthetic / mean holdout. About 1 or above is healthy; well below 1
      means synthetic windows sit closer to training data than new real data does.
    * ``share_below_holdout_p5``: share of synthetic windows closer to the training set than the
      5th percentile of the holdout distances (about 0.05 if equally distributed).
    * ``share_closer_to_train``: fraction of synthetic windows closer to a random training subset
      than to a same-sized subset of the test set (about 0.5 if no memorisation).
    """
    rng = np.random.default_rng(seed)
    train = _flat(train_data)
    test = _flat(test_data)
    synth_q = _flat(_subsample(np.asarray(synth_data), n_query, rng))
    test_q = _flat(_subsample(np.asarray(test_data), n_query, rng))

    d_synth = _nn_distance(train, synth_q)
    d_holdout = _nn_distance(train, test_q)

    m = min(len(train), len(test))
    train_ref = train[rng.choice(len(train), size=m, replace=False)]
    test_ref = test[rng.choice(len(test), size=m, replace=False)]
    d_to_train_ref = _nn_distance(train_ref, synth_q)
    d_to_test_ref = _nn_distance(test_ref, synth_q)

    holdout_p5 = float(np.percentile(d_holdout, 5))
    return {
        "dcr_synth_mean": float(d_synth.mean()),
        "dcr_synth_p5": float(np.percentile(d_synth, 5)),
        "dcr_holdout_mean": float(d_holdout.mean()),
        "dcr_holdout_p5": holdout_p5,
        "dcr_ratio": float(d_synth.mean() / (d_holdout.mean() + 1e-12)),
        "share_below_holdout_p5": float((d_synth < holdout_p5).mean()),
        "share_closer_to_train": float((d_to_train_ref < d_to_test_ref).mean()),
    }


def membership_inference_auc(
    members: np.ndarray, non_members: np.ndarray, synth: np.ndarray, n: int = 2000, seed: int = 0
) -> Dict[str, float]:
    """
    Distance-based membership-inference attack. The attacker sees only the synthetic set and
    guesses that a real window was in the training data when it lies close to a synthetic window.
    ``auc`` is the ROC-AUC of that guess between training windows (members) and unseen real windows
    (non-members) of equal number: 0.5 means the attacker learns nothing, values well above 0.5
    mean the synthetic data leaks who was in the training set.
    Caveat: members and non-members come from different periods, so a little distribution shift
    can lift the AUC above 0.5 without any leakage; read it next to the DCR baseline.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    m = min(n, len(members), len(non_members))
    if m < 20:
        return {"auc": float("nan"), "n_each": int(m)}
    mem = _flat(_subsample(np.asarray(members), m, rng))
    non = _flat(_subsample(np.asarray(non_members), m, rng))
    ref = _flat(np.asarray(synth))
    d = _nn_distance(ref, np.concatenate([mem, non]))
    labels = np.r_[np.ones(m), np.zeros(m)]
    return {"auc": float(roc_auc_score(labels, -d)), "n_each": int(m)}


def class_separability(
    x: np.ndarray, y: np.ndarray, max_samples: int = 20000, folds: int = 3, seed: int = 0
) -> float:
    """
    Cross-validated ROC-AUC of a classifier that separates the two classes WITHIN one dataset
    (window summary features). Compute it on the real training windows and on the synthetic set:
    a synthetic value near 0.5 means the label is ignored by the generator (synthetic classes
    are not separable); a high synthetic value together with a poor TSTR means the generator
    separates its classes by a signal that does not exist in real data.
    Note: real fraud windows overlap heavily, so the real value is an upper bound.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from src.downstream import extract_features

    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or min(np.bincount(y)) < folds:
        return float("nan")
    rng = np.random.default_rng(seed)
    if len(x) > max_samples:
        keep = rng.choice(len(x), max_samples, replace=False)
        x, y = x[keep], y[keep]
        if min(np.bincount(y, minlength=2)) < folds:
            return float("nan")
    feats = extract_features(x)
    aucs = []
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(feats, y):
        clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=seed)
        clf.fit(feats[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(feats[te])[:, 1]))
    return float(np.mean(aucs))
