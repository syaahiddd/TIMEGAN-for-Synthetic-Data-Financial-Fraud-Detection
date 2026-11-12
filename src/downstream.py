"""
Downstream utility benchmark for synthetic fraud data.

Compares classifiers trained on different training sets, all evaluated on the same untouched
real test split:

  TRTR     train on real                        (reference / ceiling)
  TSTR     train on synthetic                   (the thesis claim)
  TSRTR    real + synthetic fraud windows       (augmentation)
  SMOTE    real, minority class oversampled     (classical baseline)

Protocol, identical for every scenario:
  * the same classifier and hyper-parameters (XGBoost by default) and the same class-weighting
    policy (fraud windows weighted n_neg / n_pos of the scenario's own training labels);
  * the decision threshold is chosen on the real VALIDATION split (max F1), never on the test set;
  * metrics: precision, recall, F1 (at that threshold), ROC-AUC, PR-AUC (threshold-free).
    PR-AUC is the primary metric for rare-event data;
  * several random seeds -> mean and std across seeds; a moving-block bootstrap over the test
    windows (blocks, because neighbouring windows overlap) gives a 95% interval for the
    seed-averaged prediction.

``parity_table`` then checks the "within 5% of TRTR" criterion per metric.
"""

import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors

METRICS = ("precision", "recall", "f1", "roc_auc", "pr_auc")

Dataset = Tuple[np.ndarray, np.ndarray]  # (windows (N, T, D), labels (N,))
_XGB_FALLBACK_WARNED = False


# -------------------------------------------------------------------------
# Feature representation
# -------------------------------------------------------------------------

def extract_features(sequences: np.ndarray, method: str = "summary") -> np.ndarray:
    """(N, T, D) windows -> (N, F) tabular features for gradient boosting."""
    n, t, d = sequences.shape
    if method == "flatten":
        return sequences.reshape(n, t * d)
    if method == "summary":
        return np.hstack([
            sequences.mean(axis=1), sequences.std(axis=1),
            sequences.min(axis=1), sequences.max(axis=1),
        ])
    raise ValueError(f"unknown representation method: {method!r}")


# -------------------------------------------------------------------------
# Baselines and helpers
# -------------------------------------------------------------------------

def smote_oversample(
    x: np.ndarray, y: np.ndarray, ratio: float = 1.0, k: int = 5, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    SMOTE-style oversampling of the positive class in feature space: synthetic positives are
    random interpolations between a positive sample and one of its k nearest positive neighbours.
    Positives are added until n_pos = ratio * n_neg. (Overlapping windows make neighbours very
    similar, so this baseline is a generous one for the real data.)
    """
    y = np.asarray(y).astype(int)
    pos = x[y == 1]
    n_neg = int((y == 0).sum())
    n_new = int(ratio * n_neg) - len(pos)
    if n_new <= 0 or len(pos) < 2:
        return x, y
    rng = np.random.default_rng(seed)
    k = min(k, len(pos) - 1)
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(pos).kneighbors(pos, return_distance=False)
    base = rng.integers(0, len(pos), n_new)
    other = neighbours[base, rng.integers(1, k + 1, n_new)]
    lam = rng.random((n_new, 1))
    new = pos[base] + lam * (pos[other] - pos[base])
    return np.vstack([x, new]), np.concatenate([y, np.ones(n_new, dtype=int)])


def default_classifier_factory(seed: int):
    """XGBoost with fixed hyper-parameters (falls back to scikit-learn boosting if not installed)."""
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
            random_state=seed, n_jobs=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        global _XGB_FALLBACK_WARNED
        if not _XGB_FALLBACK_WARNED:
            warnings.warn("xgboost is not installed; falling back to HistGradientBoostingClassifier")
            _XGB_FALLBACK_WARNED = True
        return HistGradientBoostingClassifier(
            max_iter=200, max_depth=5, learning_rate=0.05, random_state=seed
        )


def class_weights(y: np.ndarray) -> np.ndarray:
    """Sample weights: positives get n_neg / n_pos, negatives 1 (all ones if balanced)."""
    y = np.asarray(y).astype(int)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = int((y == 0).sum())
    return np.where(y == 1, n_neg / n_pos, 1.0)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold maximising F1 (used on the validation split)."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    """Precision / recall / F1 at ``threshold`` plus threshold-free ROC-AUC and PR-AUC."""
    y_true = np.asarray(y_true).astype(int)
    preds = (scores >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary", zero_division=0)
    single_class = len(np.unique(y_true)) < 2
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "roc_auc": float("nan") if single_class else float(roc_auc_score(y_true, scores)),
        "pr_auc": float("nan") if single_class else float(average_precision_score(y_true, scores)),
    }


def _block_bootstrap_ci(
    y: np.ndarray, scores: np.ndarray, threshold: float,
    n_boot: int, block: int, rng: np.random.Generator,
) -> Dict[str, Tuple[float, float]]:
    """95% interval per metric from a moving-block bootstrap of the (ordered) test windows."""
    n = len(y)
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    draws: Dict[str, List[float]] = {m: [] for m in METRICS}
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        if y[idx].sum() == 0:
            continue
        for name, value in compute_metrics(y[idx], scores[idx], threshold).items():
            draws[name].append(value)
    out = {}
    for name, values in draws.items():
        out[name] = (
            (float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5)))
            if values else (float("nan"), float("nan"))
        )
    return out


# -------------------------------------------------------------------------
# Benchmark
# -------------------------------------------------------------------------

class DownstreamBenchmark:
    """
    Run TRTR / TSTR / TSRTR / SMOTE under one protocol and return a tidy results table.

    Args:
        seeds:              classifier seeds (mean/std are taken across these).
        n_bootstrap:        block-bootstrap resamples for the 95% interval (0 disables).
        bootstrap_block:    block length in test windows.
        classifier_factory: ``seed -> estimator`` with fit(..., sample_weight) / predict_proba.
        repr_method:        'summary' (mean/std/min/max over time) or 'flatten'.
    """

    def __init__(
        self,
        seeds: Sequence[int] = (0, 1, 2, 3, 4),
        n_bootstrap: int = 100,
        bootstrap_block: int = 100,
        classifier_factory: Optional[Callable[[int], object]] = None,
        repr_method: str = "summary",
    ):
        self.seeds = tuple(seeds)
        self.n_bootstrap = n_bootstrap
        self.bootstrap_block = bootstrap_block
        self.classifier_factory = classifier_factory or default_classifier_factory
        self.repr_method = repr_method

    # ---- one scenario -------------------------------------------------------------
    def _evaluate_scenario(
        self, name: str, train: Tuple[np.ndarray, np.ndarray],
        val: Tuple[np.ndarray, np.ndarray], test: Tuple[np.ndarray, np.ndarray],
    ) -> List[Dict[str, object]]:
        x_tr, y_tr = train
        x_va, y_va = val
        x_te, y_te = test
        nan_rows = [
            dict(scenario=name, metric=m, mean=np.nan, std=np.nan, ci_low=np.nan, ci_high=np.nan,
                 n_seeds=0, threshold=np.nan)
            for m in METRICS
        ]
        if len(np.unique(y_tr)) < 2:
            warnings.warn(f"scenario {name!r}: training labels contain a single class; skipped")
            return nan_rows

        weights = class_weights(y_tr)
        per_seed: List[Dict[str, float]] = []
        thresholds, val_scores, test_scores = [], [], []
        for seed in self.seeds:
            clf = self.classifier_factory(seed)
            clf.fit(x_tr, y_tr, sample_weight=weights)
            p_val = clf.predict_proba(x_va)[:, 1]
            p_test = clf.predict_proba(x_te)[:, 1]
            thr = best_f1_threshold(y_va, p_val)
            per_seed.append(compute_metrics(y_te, p_test, thr))
            thresholds.append(thr)
            val_scores.append(p_val)
            test_scores.append(p_test)

        ci = {m: (np.nan, np.nan) for m in METRICS}
        if self.n_bootstrap > 0:
            ens_val, ens_test = np.mean(val_scores, axis=0), np.mean(test_scores, axis=0)
            ens_thr = best_f1_threshold(y_va, ens_val)
            ci = _block_bootstrap_ci(
                np.asarray(y_te).astype(int), ens_test, ens_thr, self.n_bootstrap,
                self.bootstrap_block, np.random.default_rng(12345),
            )

        rows = []
        for m in METRICS:
            values = np.array([s[m] for s in per_seed], dtype=float)
            rows.append(dict(
                scenario=name, metric=m, mean=float(np.nanmean(values)),
                std=float(np.nanstd(values)), ci_low=ci[m][0], ci_high=ci[m][1],
                n_seeds=len(self.seeds), threshold=float(np.mean(thresholds)),
            ))
        return rows

    # ---- all scenarios ---------------------------------------------------------------
    def run(
        self,
        real_train: Dataset,
        real_val: Dataset,
        real_test: Dataset,
        synth_train: Optional[Dataset] = None,
        include_baselines: bool = True,
        include_trtr: bool = True,
        augment_pos_neg_ratio: float = 0.5,
        smote_ratio: float = 0.5,
    ) -> pd.DataFrame:
        """
        Evaluate all scenarios. ``real_*`` and ``synth_train`` are ``(windows, labels)``.
        TSRTR adds synthetic fraud windows to the real training set until fraud reaches
        ``augment_pos_neg_ratio`` x (real normal count); SMOTE oversamples to ``smote_ratio``.
        """
        feat = lambda d: (extract_features(d[0], self.repr_method), np.asarray(d[1]).astype(int))  # noqa: E731
        tr, va, te = feat(real_train), feat(real_val), feat(real_test)

        scenarios: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"TRTR (real)": tr} if include_trtr else {}
        if synth_train is not None:
            sx, sy = feat(synth_train)
            scenarios["TSTR (synthetic)"] = (sx, sy)
            n_pos, n_neg = int((tr[1] == 1).sum()), int((tr[1] == 0).sum())
            n_add = min(int((sy == 1).sum()), max(int(augment_pos_neg_ratio * n_neg) - n_pos, 0))
            if n_add > 0:
                add = sx[sy == 1][:n_add]
                scenarios["TSRTR (real + synthetic fraud)"] = (
                    np.vstack([tr[0], add]), np.concatenate([tr[1], np.ones(len(add), dtype=int)])
                )
        if include_baselines:
            scenarios["SMOTE (real)"] = smote_oversample(tr[0], tr[1], ratio=smote_ratio, seed=0)

        rows: List[Dict[str, object]] = []
        for name, train in scenarios.items():
            rows.extend(self._evaluate_scenario(name, train, va, te))
        return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Reporting
# -------------------------------------------------------------------------

def summary_table(results: pd.DataFrame) -> pd.DataFrame:
    """Readable metric x scenario table with 'mean ± std' cells."""
    cell = results.assign(text=results.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1))
    table = cell.pivot(index="metric", columns="scenario", values="text")
    return table.reindex(list(METRICS))[list(dict.fromkeys(results["scenario"]))]


def parity_table(
    results: pd.DataFrame, reference: str = "TRTR (real)", target: float = 0.05
) -> pd.DataFrame:
    """
    Relative gap to the reference scenario per metric: (reference - scenario) / reference.
    ``within_target`` is True when the scenario is within ``target`` (default 5%) of the reference
    in EITHER direction: a scenario far above the reference (e.g. recall 0.82 vs 0.71 because
    the threshold flags almost everything) is a degenerate result, not parity.
    """
    ref = results[results["scenario"] == reference].set_index("metric")["mean"]
    rows = []
    for scenario in results["scenario"].unique():
        if scenario == reference:
            continue
        cur = results[results["scenario"] == scenario].set_index("metric")["mean"]
        for m in METRICS:
            gap = (ref[m] - cur[m]) / ref[m] if ref[m] and not np.isnan(ref[m]) else np.nan
            rows.append(dict(
                scenario=scenario, metric=m, reference=float(ref[m]), value=float(cur[m]),
                relative_gap=float(gap), within_target=bool(abs(gap) <= target) if not np.isnan(gap) else False,
            ))
    return pd.DataFrame(rows)


def make_validation_selector(
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_synth: int = 10000,
    fraud_share: float = 0.5,
    fraud_masks: Optional[np.ndarray] = None,
    seed: int = 0,
):
    """
    Build a ``select_fn`` for ``TimeGAN.fit``: generate a balanced synthetic set, train a fast
    classifier on it and return its PR-AUC on the REAL VALIDATION windows (higher is better).
    The test split is never touched. The validation labels are used to pick a checkpoint, so
    report this in the write-up; with few validation fraud events the choice is noisy.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score

    y_val = np.asarray(y_val).astype(int)
    if len(np.unique(y_val)) < 2:
        raise ValueError("validation windows need both classes for checkpoint selection")
    feats_val = extract_features(x_val)
    n_fraud = int(round(n_synth * fraud_share))

    def select(model) -> float:
        kw = {"fraud_masks": fraud_masks} if fraud_masks is not None else {}
        x, y = model.generate_balanced(n_synth - n_fraud, n_fraud, seed=seed, **kw)
        if len(np.unique(y)) < 2:
            return float("nan")
        clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, random_state=seed)
        clf.fit(extract_features(x), y)
        return float(average_precision_score(y_val, clf.predict_proba(feats_val)[:, 1]))

    return select
