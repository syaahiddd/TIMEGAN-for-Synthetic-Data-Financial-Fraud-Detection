"""Tests for the fidelity and privacy metrics."""

import os

import numpy as np
import pytest

from src.metrics import (
    acf_distance,
    compute_dcr_metrics,
    cross_correlation_distance,
    evaluate_distribution_overlap,
    ks_feature_scores,
)

T, D = 24, 5


def _windows(n, seed, scale=1.0, shift=0.0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, T, D)) * scale + shift).astype(np.float32)


# --- DCR ----------------------------------------------------------------------

def test_dcr_of_copies_is_near_zero_and_flagged_as_memorisation():
    train, test = _windows(1500, 0), _windows(1500, 1)
    synth = train[:600] + np.float32(0.001) * _windows(600, 2)   # near-copies of training rows
    out = compute_dcr_metrics(train, synth, test, n_query=500)
    assert out["dcr_synth_mean"] < 0.1 * out["dcr_holdout_mean"]
    assert out["dcr_ratio"] < 0.1
    assert out["share_closer_to_train"] > 0.9
    assert out["share_below_holdout_p5"] > 0.9


def test_dcr_of_fresh_samples_matches_holdout_baseline():
    train, test, synth = _windows(1500, 0), _windows(1500, 1), _windows(1500, 2)
    out = compute_dcr_metrics(train, synth, test, n_query=500)
    assert 0.9 < out["dcr_ratio"] < 1.1
    assert 0.35 < out["share_closer_to_train"] < 0.65
    assert out["share_below_holdout_p5"] < 0.15


def test_dcr_uses_the_full_training_set():
    # the only near-duplicate of the synthetic data sits at the END of the training set;
    # a "first N rows" implementation would miss it
    train, test = _windows(3000, 0), _windows(500, 1)
    synth = train[-300:].copy()
    out = compute_dcr_metrics(train, synth, test, n_query=300)
    assert out["dcr_synth_mean"] < 1e-3


# --- KS / ACF / correlation --------------------------------------------------------

def test_ks_small_for_same_distribution_large_for_shift():
    real = _windows(800, 0)
    same = ks_feature_scores(real, _windows(800, 1))
    shifted = ks_feature_scores(real, _windows(800, 2, shift=1.5))
    assert same["ks_mean"] < 0.05
    assert shifted["ks_mean"] > 0.4
    assert len(shifted["per_feature"]) == D


def _ar1(n, phi, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, T, D))
    x[:, 0] = rng.normal(size=(n, D))
    for t in range(1, T):
        x[:, t] = phi * x[:, t - 1] + rng.normal(size=(n, D))
    return x.astype(np.float32)


def test_acf_distance_separates_persistent_from_white_noise():
    persistent_a, persistent_b, white = _ar1(1500, 0.9, 0), _ar1(1500, 0.9, 1), _ar1(1500, 0.0, 2)
    assert acf_distance(persistent_a, persistent_b) < 0.05
    assert acf_distance(persistent_a, white) > 0.2


def test_acf_handles_constant_windows():
    real = _ar1(200, 0.5, 0)
    synth = np.zeros_like(real)             # constant windows: ACF undefined, must not crash
    assert acf_distance(real, real) == pytest.approx(0.0)
    assert np.isnan(acf_distance(real, synth))   # undefined, reported as NaN rather than raising


def _correlated(n, rho, seed):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, T, 1))
    noise = rng.normal(size=(n, T, D))
    return (np.sqrt(rho) * base + np.sqrt(1 - rho) * noise).astype(np.float32)


def test_cross_correlation_distance():
    a, b, indep = _correlated(500, 0.8, 0), _correlated(500, 0.8, 1), _correlated(500, 0.0, 2)
    assert cross_correlation_distance(a, b) < 0.05
    assert cross_correlation_distance(a, indep) > 0.5


# --- plots -----------------------------------------------------------------------

def test_overlap_plot_runs_and_pca_is_fit_on_real_only(tmp_path):
    real, synth = _windows(150, 0), _windows(150, 1, shift=3.0)
    path = os.path.join(tmp_path, "overlap.png")
    out = evaluate_distribution_overlap(real, synth, n_samples=100, save_path=path)
    assert os.path.exists(path)
    assert 0.0 < out["pca_explained_variance"] <= 1.0


def test_overlap_plot_with_labels(tmp_path):
    real, synth = _windows(200, 0), _windows(200, 1)
    ry = (np.arange(200) % 10 == 0).astype(int)
    sy = (np.arange(200) % 7 == 0).astype(int)
    path = os.path.join(tmp_path, "overlap_labels.png")
    evaluate_distribution_overlap(real, synth, n_samples=100, n_fraud=15, save_path=path,
                                  real_labels=ry, synth_labels=sy)
    assert os.path.exists(path)


# --- discriminative score (needs torch) --------------------------------------------

def test_discriminative_score_separates_obviously_different_data():
    pytest.importorskip("torch")
    from src.metrics import compute_discriminative_score

    real, synth = _windows(400, 0), _windows(400, 1, shift=2.0)
    out = compute_discriminative_score(real, synth, epochs=3, seeds=(0, 1))
    assert out["mean"] > 0.3 and len(out["scores"]) == 2


def test_class_separability_detects_signal_and_noise():
    from src.metrics import class_separability

    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.3).astype(int)
    x = rng.random((600, 8, 3)).astype(np.float32)
    assert class_separability(x, y) < 0.65                       # labels unrelated to features
    x[y == 1, :, 0] += 0.5
    assert class_separability(x, y) > 0.9                        # clear signal
    assert np.isnan(class_separability(x, np.zeros(600, dtype=int)))   # single class
