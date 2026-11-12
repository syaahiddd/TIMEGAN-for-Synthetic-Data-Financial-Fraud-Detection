"""
Post-hoc changes to a synthetic set, applied AFTER generation (no GAN retraining).

Motivation: the diagnostics showed that the synthetic classes are far easier to separate than the
real ones (class separability 0.9998 vs 0.973 on Credit Card, 0.859 vs 0.463 on PaySim) and that
the generator emits soft values for one-hot columns. These helpers test, cheaply, whether
removing those artefacts helps the TSTR result.

  binarize       soft one-hot / flag columns -> exact 0/1 (as in the real data)
  add_noise      Gaussian noise, scaled by the real per-feature std, on continuous columns
  diverse_subset keep a cluster-balanced subset of the fraud windows (less clumping)

Choice among variants is made on the real VALIDATION split only (see scripts/run_variants.py).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def binary_columns(x_real: np.ndarray, max_windows: int = 20000, seed: int = 0) -> np.ndarray:
    """Boolean mask (D,) of features whose real values are only 0 or 1 (one-hot / flag columns)."""
    x_real = np.asarray(x_real)
    if len(x_real) > max_windows:
        idx = np.random.default_rng(seed).choice(len(x_real), max_windows, replace=False)
        x_real = x_real[idx]
    flat = x_real.reshape(-1, x_real.shape[-1])
    return ((flat == 0) | (flat == 1)).all(axis=0)


def feature_std(x_real: np.ndarray) -> np.ndarray:
    """Per-feature std of the real values pooled over windows and time steps, shape (D,)."""
    flat = np.asarray(x_real).reshape(-1, np.asarray(x_real).shape[-1])
    return flat.std(axis=0)


def binarize(x: np.ndarray, cols: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Copy of ``x`` with the ``cols`` features set to exact 0/1 (>= threshold -> 1)."""
    out = np.array(x, copy=True)
    if cols.any():
        out[..., cols] = (out[..., cols] >= threshold).astype(out.dtype)
    return out


def add_noise(
    x: np.ndarray, sigma: float, std: np.ndarray, skip_cols: Optional[np.ndarray] = None,
    seed: int = 0, lo: float = 0.0, hi: float = 1.0,
) -> np.ndarray:
    """
    Add N(0, (sigma * std)^2) independently to every value, then clip to the scaler range [lo, hi].
    ``skip_cols`` (e.g. the binary columns) are left unchanged. sigma = 0 returns a copy.
    """
    out = np.array(x, copy=True)
    if sigma <= 0:
        return out
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=out.shape).astype(out.dtype) * (sigma * std).astype(out.dtype)
    if skip_cols is not None and skip_cols.any():
        noise[..., skip_cols] = 0.0
    return np.clip(out + noise, lo, hi)


def diverse_subset(
    x: np.ndarray, n_keep: int, n_clusters: int = 200, seed: int = 0
) -> np.ndarray:
    """
    Indices of ``n_keep`` windows chosen round-robin across k-means clusters (window summary
    features), so dense clumps are thinned and sparse regions keep all their members.
    """
    from sklearn.cluster import MiniBatchKMeans

    from src.downstream import extract_features

    n = len(x)
    n_keep = min(n_keep, n)
    if n_keep >= n:
        return np.arange(n)
    k = max(2, min(n_clusters, n // 5))
    labels = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3).fit_predict(extract_features(x))
    rng = np.random.default_rng(seed)
    pools = [list(rng.permutation(np.flatnonzero(labels == c))) for c in range(k)]
    pools = [p for p in pools if p]
    chosen = []
    while len(chosen) < n_keep:
        for p in pools:
            if p and len(chosen) < n_keep:
                chosen.append(p.pop())
    return np.sort(np.array(chosen))


@dataclass(frozen=True)
class Variant:
    binarize: bool = False
    noise: float = 0.0
    diverse: bool = False

    @property
    def name(self) -> str:
        parts = (["bin"] if self.binarize else []) + ([f"noise{self.noise:g}"] if self.noise > 0 else []) \
            + (["diverse"] if self.diverse else [])
        return "+".join(parts) or "base"


# Levels go up to 2 x the real std because the benchmark classifier sees window summaries (mean over
# time steps), which average independent noise away: small levels barely change what it sees.
def make_variants(has_binary: bool, noise_levels=(0.25, 0.5, 1.0, 2.0)) -> list:
    """The variant grid. Binarising is skipped when the data has no binary columns (Credit Card)."""
    out = [Variant()]
    if has_binary:
        out.append(Variant(binarize=True))
    for s in noise_levels:
        out.append(Variant(binarize=has_binary, noise=s))
    out.append(Variant(binarize=has_binary, diverse=True))
    return out


def apply_variant(
    v: Variant, x_syn: np.ndarray, y_syn: np.ndarray, binary_cols: np.ndarray, std: np.ndarray,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply one variant to a synthetic set; labels follow the windows that are kept."""
    x, y = x_syn, np.asarray(y_syn)
    if v.diverse:
        fraud = np.flatnonzero(y == 1)
        keep = diverse_subset(x[fraud], max(len(fraud) // 2, 1), seed=seed)
        idx = np.sort(np.concatenate([np.flatnonzero(y == 0), fraud[keep]]))
        x, y = x[idx], y[idx]
    if v.binarize:
        x = binarize(x, binary_cols)
    if v.noise > 0:
        x = add_noise(x, v.noise, std, skip_cols=binary_cols, seed=seed)
    return x, y
