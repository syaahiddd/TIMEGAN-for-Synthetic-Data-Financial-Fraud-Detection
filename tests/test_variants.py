"""Post-hoc variants: helper functions and the runner (with a stand-in generator, no PyTorch)."""

import json
import os
import runpy
import sys
import types

import numpy as np
import pandas as pd
import pytest
import yaml

from src.postprocess import (
    Variant, add_noise, apply_variant, binarize, binary_columns, diverse_subset, feature_std, make_variants,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _windows(n=300, t=6, d=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, t, d)).astype(np.float32)
    x[..., 3] = (x[..., 3] > 0.5)           # last column is binary
    return x


def test_binary_columns_and_binarize():
    x = _windows()
    cols = binary_columns(x)
    assert cols.tolist() == [False, False, False, True]
    soft = x.copy()
    soft[..., 3] = np.random.default_rng(1).random(soft[..., 3].shape)
    out = binarize(soft, cols)
    assert set(np.unique(out[..., 3])) <= {0.0, 1.0}
    assert np.allclose(out[..., :3], soft[..., :3])          # continuous columns untouched
    assert not np.shares_memory(out, soft)


def test_noise_scale_clip_and_skip():
    x = _windows()
    cols, std = binary_columns(x), feature_std(x)
    assert np.array_equal(add_noise(x, 0.0, std), x)
    noisy = add_noise(x, 0.5, std, skip_cols=cols, seed=3)
    assert noisy.min() >= 0 and noisy.max() <= 1
    assert np.array_equal(noisy[..., 3], x[..., 3])           # binary column skipped
    assert np.abs(noisy[..., :3] - x[..., :3]).mean() > 0.05
    small = add_noise(x, 0.05, std, skip_cols=cols, seed=3)
    assert np.abs(small[..., :3] - x[..., :3]).mean() < np.abs(noisy[..., :3] - x[..., :3]).mean()
    assert np.array_equal(add_noise(x, 0.3, std, seed=9), add_noise(x, 0.3, std, seed=9))   # reproducible


def test_diverse_subset_thins_a_clump():
    rng = np.random.default_rng(0)
    clump = rng.normal(0.2, 0.01, (400, 6, 4))
    spread = rng.normal(0.8, 0.2, (40, 6, 4))
    x = np.concatenate([clump, spread]).astype(np.float32)
    idx = diverse_subset(x, 100, n_clusters=20, seed=0)
    assert len(idx) == 100 and len(set(idx)) == 100
    assert (idx >= 400).sum() >= 2 * 100 * (40 / 440)           # sparse windows over-represented vs natural 9%
    assert len(diverse_subset(x, 10_000)) == len(x)


def test_variant_grid_and_apply():
    assert [v.name for v in make_variants(False)] == ["base", "noise0.25", "noise0.5", "noise1", "noise2", "diverse"]
    assert [v.name for v in make_variants(True)][:3] == ["base", "bin", "bin+noise0.25"]
    x = _windows(200)
    y = (np.arange(200) % 4 == 0).astype(int)
    cols, std = binary_columns(x), feature_std(x)
    xv, yv = apply_variant(Variant(diverse=True), x, y, cols, std, seed=0)
    assert len(xv) == len(yv) and (yv == 0).sum() == (y == 0).sum() and (yv == 1).sum() == (y == 1).sum() // 2
    xb, yb = apply_variant(Variant(), x, y, cols, std)
    assert np.array_equal(xb, x) and np.array_equal(yb, y)


class _Gen:
    """Stand-in generator: class-conditional Gaussian; clean fraud (very separable)."""
    step_cond = False

    def __init__(self, *a, **k):
        self.d, self.t = 30, 24

    @classmethod
    def load(cls, path, device=None):
        return cls()

    def generate_balanced(self, n_normal, n_fraud, seed=None, fraud_masks=None):
        rng = np.random.default_rng(seed)
        x = np.clip(0.5 + 0.1 * rng.normal(size=(n_normal + n_fraud, self.t, self.d)), 0, 1).astype(np.float32)
        y = np.r_[np.zeros(n_normal, int), np.ones(n_fraud, int)]
        x[y == 1, :, :4] += 0.3
        order = rng.permutation(len(y))
        return np.clip(x[order], 0, 1), y[order]


def _fake_cc_csv(path, n=6000):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Time": np.sort(rng.integers(0, 150000, n)).astype(float)})
    fraud = rng.random(n) < 0.03
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(size=n) + (fraud * 1.5 if i <= 4 else 0)
    df["Amount"] = rng.exponential(60, n)
    df["Class"] = fraud.astype(int)
    df.to_csv(path, index=False)


def test_runner_end_to_end_and_never_overwrites_source(tmp_path, monkeypatch):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "creditcard.yaml")))
    csv = tmp_path / "cc.csv"
    _fake_cc_csv(csv)
    cfg["path"] = str(csv)
    cfg_dir = tmp_path / "root" / "configs"
    cfg_dir.mkdir(parents=True)
    yaml.safe_dump(cfg, open(cfg_dir / "creditcard.yaml", "w"))

    src = tmp_path / "final" / "creditcard" / "seed0" / "checkpoints"
    src.mkdir(parents=True)
    (src / "timegan.pt").write_bytes(b"x")
    fake = types.ModuleType("src.timegan")
    fake.TimeGAN, fake.get_device, fake.set_seed = _Gen, (lambda: "cpu"), (lambda s: np.random.seed(s))
    monkeypatch.setitem(sys.modules, "src.timegan", fake)

    script = os.path.join(ROOT, "scripts", "run_variants.py")
    ns = runpy.run_path(script, run_name="not_main")
    monkeypatch.setitem(ns["main"].__globals__, "ROOT", str(tmp_path / "root"))   # configs live here
    out = tmp_path / "final_v2"
    monkeypatch.setattr(sys, "argv", [
        "run_variants.py", "--src-root", str(tmp_path / "final"), "--out-root", str(out),
        "--datasets", "creditcard", "--gan-seeds", "1", "--seeds", "2", "--bootstrap", "10",
        "--n-synth", "2000", "--data-root", str(tmp_path), "--noise-levels", "3", "10"])
    ns["main"]()

    run = out / "creditcard" / "seed0"
    summary = json.load(open(run / "variants_summary.json"))
    assert set(summary["variants"]) == {"base", "noise3", "noise10", "diverse"}
    assert summary["selected_by_validation"] in summary["variants"]
    seps = {k: v["separability_cv_auc"] for k, v in summary["variants"].items()}
    assert seps["noise10"] < seps["base"]                         # noise lowers class separability
    bench = pd.read_csv(run / "variants_benchmark.csv")
    assert {"reference", "base", "noise10"} <= set(bench["variant"])
    assert (bench["variant"] == "reference").sum() == 10           # TRTR + SMOTE x 5 metrics, once
    assert (out / "creditcard" / "VARIANTS_SUMMARY.md").exists()
    text = open(out / "creditcard" / "VARIANTS_SUMMARY.md").read()
    assert "SELECTED on validation" in text and "TRTR (real)" in text
    assert os.listdir(tmp_path / "final" / "creditcard" / "seed0") == ["checkpoints"]   # source untouched


def test_runner_refuses_same_folder(tmp_path, monkeypatch):
    ns = runpy.run_path(os.path.join(ROOT, "scripts", "run_variants.py"), run_name="not_main")
    monkeypatch.setattr(sys, "argv", ["run_variants.py", "--src-root", str(tmp_path), "--out-root", str(tmp_path)])
    with pytest.raises(SystemExit):
        ns["main"]()
