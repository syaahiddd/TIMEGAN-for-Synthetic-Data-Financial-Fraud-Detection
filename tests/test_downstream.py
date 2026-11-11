"""Tests for the TRTR / TSTR benchmark."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.downstream import (
    METRICS,
    DownstreamBenchmark,
    best_f1_threshold,
    class_weights,
    compute_metrics,
    extract_features,
    parity_table,
    smote_oversample,
    summary_table,
)

T, D = 24, 3


def _factory(seed):
    return HistGradientBoostingClassifier(max_iter=60, max_depth=3, random_state=seed)


def _data(n, seed, fraud_rate=0.1, informative=True, shift=1.5):
    """Windows whose fraud class has a raised feature-0 level in the last steps."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, T, D)).astype(np.float32)
    y = (rng.random(n) < fraud_rate).astype(int)
    if informative:
        x[y == 1, -8:, 0] += shift
    return x, y


def _bench(**kw):
    return DownstreamBenchmark(seeds=(0, 1), n_bootstrap=20, bootstrap_block=50,
                               classifier_factory=_factory, **kw)


# --- helpers ----------------------------------------------------------------------

def test_class_weights():
    w = class_weights(np.array([0, 0, 0, 0, 1]))
    assert w.tolist() == [1, 1, 1, 1, 4]
    assert class_weights(np.array([0, 1, 0, 1])).tolist() == [1, 1, 1, 1]


def test_best_f1_threshold_on_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr = best_f1_threshold(y, s)
    assert 0.3 < thr <= 0.8
    assert best_f1_threshold(np.zeros(5, dtype=int), s) == 0.5   # no positives: default


def test_compute_metrics_known_values():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1])
    m = compute_metrics(y, s, threshold=0.5)
    assert m["precision"] == pytest.approx(0.5)      # 1 TP, 1 FP
    assert m["recall"] == pytest.approx(0.5)         # 1 TP, 1 FN
    assert m["f1"] == pytest.approx(0.5)
    assert 0.0 <= m["roc_auc"] <= 1.0 and 0.0 <= m["pr_auc"] <= 1.0
    assert set(m) == set(METRICS)


def test_single_class_test_set_gives_nan_auc_not_an_exception():
    m = compute_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10), 0.5)
    assert np.isnan(m["roc_auc"]) and np.isnan(m["pr_auc"])


def test_extract_features_shapes():
    x = np.random.default_rng(0).normal(size=(7, T, D))
    assert extract_features(x, "summary").shape == (7, 4 * D)
    assert extract_features(x, "flatten").shape == (7, T * D)
    with pytest.raises(ValueError):
        extract_features(x, "nope")


def test_smote_reaches_target_ratio_and_interpolates():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(size=(200, 4)), rng.normal(loc=5.0, size=(10, 4))])
    y = np.array([0] * 200 + [1] * 10)
    xs, ys = smote_oversample(x, y, ratio=0.5, k=3, seed=0)
    assert (ys == 1).sum() == 100 and (ys == 0).sum() == 200
    new = xs[len(x):]
    pos = x[y == 1]
    assert new.min() >= pos.min() - 1e-9 and new.max() <= pos.max() + 1e-9   # inside the positives' range
    same_x, same_y = smote_oversample(x, y, ratio=0.01)                      # already above target
    assert len(same_x) == len(x)


# --- full benchmark ---------------------------------------------------------------------

def test_informative_synthetic_data_reaches_parity_and_random_labels_do_not():
    real_train, val, test = _data(4000, 0), _data(1500, 1), _data(1500, 2)
    good_synth = _data(4000, 3)                       # same process as the real data
    bad_x, _ = _data(4000, 4, informative=False)
    bad_y = (np.random.default_rng(5).random(4000) < 0.5).astype(int)   # labels unrelated to features

    res = _bench().run(real_train, val, test, synth_train=good_synth)
    par = parity_table(res)
    tstr = par[par["scenario"] == "TSTR (synthetic)"].set_index("metric")
    assert bool(tstr.loc["pr_auc", "within_target"]) and bool(tstr.loc["roc_auc", "within_target"])

    res_bad = _bench().run(real_train, val, test, synth_train=(bad_x, bad_y), include_baselines=False)
    par_bad = parity_table(res_bad)
    par_bad = par_bad[par_bad["scenario"] == "TSTR (synthetic)"].set_index("metric")
    assert not bool(par_bad.loc["pr_auc", "within_target"])
    assert par_bad.loc["roc_auc", "value"] < 0.65     # near chance


def test_results_table_structure_and_scenarios():
    real_train, val, test = _data(2000, 0), _data(800, 1), _data(800, 2)
    res = _bench().run(real_train, val, test, synth_train=_data(2000, 3))
    assert set(res["metric"]) == set(METRICS)
    assert {"TRTR (real)", "TSTR (synthetic)", "SMOTE (real)"} <= set(res["scenario"])
    assert "TSRTR (real + synthetic fraud)" in set(res["scenario"])
    assert (res["n_seeds"] == 2).all()
    ok = res[res["metric"] == "pr_auc"]
    assert ((ok["ci_low"] <= ok["mean"] + 0.1) & (ok["ci_high"] >= ok["mean"] - 0.1)).all()
    table = summary_table(res)
    assert table.shape[0] == len(METRICS) and "TRTR (real)" in table.columns


def test_threshold_is_chosen_on_validation_not_on_test():
    real_train, val, test = _data(2000, 0), _data(800, 1), _data(800, 2)
    shuffled_test = (test[0], np.random.default_rng(9).permutation(test[1]))
    a = _bench().run(real_train, val, test, include_baselines=False)
    b = _bench().run(real_train, val, shuffled_test, include_baselines=False)
    assert a["threshold"].tolist() == b["threshold"].tolist()


def test_single_class_training_set_is_skipped_with_a_warning():
    real_train, val, test = _data(1500, 0), _data(600, 1), _data(600, 2)
    x, _ = _data(1500, 3)
    with pytest.warns(UserWarning, match="single class"):
        res = _bench().run(real_train, val, test, synth_train=(x, np.zeros(1500, dtype=int)),
                           include_baselines=False)
    tstr = res[res["scenario"] == "TSTR (synthetic)"]
    assert tstr["mean"].isna().all()


def test_parity_table_arithmetic():
    rows = []
    for scenario, vals in (("REF", [0.8, 0.8, 0.8, 0.9, 0.7]), ("A", [0.78, 0.8, 0.8, 0.9, 0.7]),
                           ("B", [0.5, 0.8, 0.8, 0.9, 0.7])):
        for m, v in zip(METRICS, vals):
            rows.append(dict(scenario=scenario, metric=m, mean=v, std=0.0))
    par = parity_table(pd.DataFrame(rows), reference="REF", target=0.05).set_index(["scenario", "metric"])
    assert par.loc[("A", "precision"), "relative_gap"] == pytest.approx(0.025)
    assert bool(par.loc[("A", "precision"), "within_target"])
    assert not bool(par.loc[("B", "precision"), "within_target"])


def test_parity_is_two_sided_so_a_degenerate_high_score_is_not_parity():
    rows = []
    for scenario, vals in (("REF", [0.8, 0.7, 0.8, 0.9, 0.7]), ("HIGH", [0.8, 0.9, 0.8, 0.9, 0.7])):
        for m, v in zip(METRICS, vals):
            rows.append(dict(scenario=scenario, metric=m, mean=v, std=0.0))
    par = parity_table(pd.DataFrame(rows), reference="REF", target=0.05).set_index(["scenario", "metric"])
    assert par.loc[("HIGH", "recall"), "relative_gap"] < 0          # better than the reference ...
    assert not bool(par.loc[("HIGH", "recall"), "within_target"])  # ... but not "within 5%"


def test_validation_selector_scores_a_model_that_carries_signal():
    from src.downstream import make_validation_selector

    rng = np.random.default_rng(0)

    def make(n, signal):
        y = (rng.random(n) < 0.5).astype(int)
        x = rng.random((n, 8, 3)).astype(np.float32)
        x[y == 1, :, 0] += signal
        return x, y

    class Fake:
        def __init__(self, signal):
            self.signal = signal

        def generate_balanced(self, n_normal, n_fraud, seed=None, fraud_masks=None):
            x, y = make(n_normal + n_fraud, self.signal)
            return x, y

    x_val, y_val = make(1500, 0.5)
    good = make_validation_selector(x_val, y_val, n_synth=1500)(Fake(0.5))
    bad = make_validation_selector(x_val, y_val, n_synth=1500)(Fake(-0.5))   # signal points the wrong way
    assert good > 0.9 and bad < 0.6
    with pytest.raises(ValueError):
        make_validation_selector(x_val, np.zeros(len(x_val), dtype=int))
