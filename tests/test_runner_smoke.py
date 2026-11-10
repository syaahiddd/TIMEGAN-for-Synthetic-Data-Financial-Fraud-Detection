"""
End-to-end test of scripts/run_experiment.py WITHOUT PyTorch: a small stand-in with the same
interface replaces src.timegan, so the data, metrics, benchmark, plotting and reporting code
paths of the runner are exercised on a fake credit-card CSV. (The real model is covered by
tests/test_timegan_smoke.py, which needs torch.)
"""

import json
import os
import runpy
import sys
import types

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HISTORY_KEYS = ("e_loss", "s_loss", "g_loss", "g_loss_u", "g_loss_s", "g_loss_v",
                "d_loss", "d_real_prob", "d_fake_prob", "d_update_frac", "g_grad_norm")


class _FakeTimeGAN:
    """Class-conditional Gaussian sampler with the TimeGAN interface used by the runner."""

    def __init__(self, feature_dim, seq_len, hidden_dim=0, cond_dim=0, seed=None, device=None, **kw):
        self.feature_dim, self.seq_len, self.cond_dim = feature_dim, seq_len, cond_dim
        self.mu = {0: 0.5, 1: 0.5}
        self.rng = np.random.default_rng(seed)
        self.step_cond = bool(kw.get("step_cond", False))

    def fit(self, data, labels=None, **kw):
        if labels.ndim > 1:                       # per-row flags -> window label
            labels = labels.reshape(len(labels), -1).max(axis=1)
        for c in (0, 1):
            self.mu[c] = data[labels == c].mean(axis=0)
        return {k: [0.5, 0.4, 0.3] for k in HISTORY_KEYS}

    def _draw(self, n, c):
        noise = 0.05 * self.rng.normal(size=(n, self.seq_len, self.feature_dim))
        return np.clip(self.mu[c] + noise, 0, 1).astype(np.float32)

    def generate_balanced(self, n_normal, n_fraud, seed=None, fraud_masks=None):
        if self.step_cond:
            assert fraud_masks is not None and fraud_masks.shape[1] == self.seq_len
        x = np.concatenate([self._draw(n_normal, 0), self._draw(n_fraud, 1)])
        y = np.concatenate([np.zeros(n_normal, int), np.ones(n_fraud, int)])
        order = np.random.default_rng(seed).permutation(len(y))
        return x[order], y[order]

    def diagnostics(self, data, labels=None, n=512):
        return {"latent_std_real": 0.1, "latent_std_fake": 0.1, "d_real_prob": 0.5, "d_fake_prob": 0.5}

    def save(self, path):
        with open(path, "wb") as fh:
            fh.write(b"fake")

    @classmethod
    def load(cls, path, device=None):  # pragma: no cover
        return cls(1, 1)


def _fake_creditcard_csv(path, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"Time": np.sort(rng.integers(0, 150000, n)).astype(float)})
    fraud = rng.random(n) < 0.03
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(size=n) + (fraud * 1.5 if i <= 4 else 0)
    df["Amount"] = rng.exponential(60, n)
    df["Class"] = fraud.astype(int)
    df.to_csv(path, index=False)


def test_run_experiment_smoke_end_to_end(tmp_path, monkeypatch):
    csv = tmp_path / "cc.csv"
    _fake_creditcard_csv(csv)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "creditcard.yaml")))
    cfg["path"] = str(csv)
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    fake = types.ModuleType("src.timegan")
    fake.TimeGAN = _FakeTimeGAN
    fake.get_device = lambda: "cpu"
    fake.set_seed = lambda s: np.random.seed(s)
    monkeypatch.setitem(sys.modules, "src.timegan", fake)

    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_experiment.py", "--config", str(cfg_path), "--out", str(out),
        "--data-root", str(tmp_path), "--smoke",
    ])
    runpy.run_path(os.path.join(ROOT, "scripts", "run_experiment.py"), run_name="__main__")

    for rel in ("history.csv", "benchmark.csv", "parity.csv", "metrics.json",
                "figures/pca_tsne.png", "figures/training_losses.png",
                "checkpoints/timegan.pt", "checkpoints/scaler.joblib"):
        assert (out / rel).exists(), rel

    report = json.load(open(out / "metrics.json"))
    assert report["n_features"] == 30
    assert report["split_meta"]["train"]["fraud_rows"] > 0
    assert set(report["fidelity"]) == {"normal", "fraud"}
    assert set(report["class_separability"]) == {"real_train_cv_auc", "synthetic_cv_auc"}
    assert 0.0 <= report["privacy"]["all"]["share_closer_to_train"] <= 1.0

    bench = pd.read_csv(out / "benchmark.csv")
    assert {"TRTR (real)", "TSTR (synthetic)", "SMOTE (real)"} <= set(bench["scenario"])
    assert bench["mean"].notna().all()
    parity = pd.read_csv(out / "parity.csv")
    assert {"relative_gap", "within_target"} <= set(parity.columns)
