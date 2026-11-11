"""Aggregation over GAN-seed runs and the membership-inference attack."""

import json
import os

import numpy as np
import pandas as pd

from src.metrics import membership_inference_auc
from src.reporting import aggregate_benchmark, find_runs, write_dataset_report

SCEN = ["TRTR (real)", "TSTR (synthetic)"]
METRICS = ["precision", "recall", "f1", "roc_auc", "pr_auc"]


def _fake_run(root, seed, tstr):
    d = root / f"seed{seed}"
    d.mkdir(parents=True)
    rows = [dict(scenario=s, metric=m, mean=(0.8 if s == SCEN[0] else tstr), std=0.01)
            for s in SCEN for m in METRICS]
    pd.DataFrame(rows).to_csv(d / "benchmark.csv", index=False)
    json.dump({"privacy": {"all": {"dcr_ratio": 1.0 + seed}}, "class_separability": {"synthetic_cv_auc": 0.9}},
              open(d / "metrics.json", "w"))
    return str(d)


def test_aggregate_uses_between_run_spread(tmp_path):
    runs = [_fake_run(tmp_path, 0, 0.6), _fake_run(tmp_path, 1, 0.8)]
    agg = aggregate_benchmark(runs).set_index(["scenario", "metric"])
    cell = agg.loc[("TSTR (synthetic)", "pr_auc")]
    assert abs(cell["mean"] - 0.7) < 1e-9 and abs(cell["std"] - np.std([0.6, 0.8], ddof=1)) < 1e-9
    assert cell["n_runs"] == 2
    assert agg.loc[("TRTR (real)", "f1"), "std"] == 0.0


def test_unfinished_runs_are_ignored_and_report_is_written(tmp_path):
    _fake_run(tmp_path, 0, 0.78)
    (tmp_path / "seed1").mkdir()                       # no metrics.json: still running
    assert len(find_runs(str(tmp_path))) == 1
    path = write_dataset_report(str(tmp_path), "fake")
    text = open(path).read()
    assert "TSTR is within 5% of TRTR on" in text and "Only 1 GAN" in text
    assert os.path.exists(tmp_path / "final_parity.csv")
    assert write_dataset_report(str(tmp_path / "missing"), "x") == ""


def test_membership_attack_detects_copies_and_is_chance_otherwise():
    rng = np.random.default_rng(0)
    mk = lambda n: rng.normal(size=(n, 4, 3)).astype(np.float32)
    members, non, synth = mk(600), mk(600), mk(600)
    assert 0.4 < membership_inference_auc(members, non, synth, n=500)["auc"] < 0.6
    leaky = np.concatenate([members[:500] + 1e-3, mk(100)])
    assert membership_inference_auc(members, non, leaky, n=500)["auc"] > 0.9
    assert np.isnan(membership_inference_auc(members[:5], non[:5], synth)["auc"])
