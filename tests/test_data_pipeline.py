"""Tests for the config-driven data pipeline: no leakage, correct shapes and labels."""

import os

import numpy as np
import pandas as pd
import pytest

from src.config import DatasetConfig, load_config
from src.data_loader import (
    build_windows,
    load_dataset,
    prepare_dataframe,
    split_and_window,
    window_labels,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _toy(n=1000, d=3, seed=0):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, d))
    labels = np.zeros(n, dtype=int)
    labels[rng.choice(n, size=max(5, n // 50), replace=False)] = 1
    return features, labels, [f"f{i}" for i in range(d)]


# --- windows ---------------------------------------------------------------

def test_build_windows_matches_naive_loop():
    arr = np.random.default_rng(1).normal(size=(60, 4))
    for stride in (1, 3, 7):
        naive = np.array(
            [arr[i:i + 10] for i in range(0, len(arr) - 10 + 1, stride)], dtype=np.float32
        )
        np.testing.assert_allclose(build_windows(arr, 10, stride), naive, rtol=1e-6)


def test_build_windows_too_short_raises():
    with pytest.raises(ValueError):
        build_windows(np.zeros((5, 2)), seq_len=10)


def test_window_labels_modes():
    labels = np.array([0, 0, 1, 0, 0, 0, 0, 1])
    # windows of length 3 start at rows 0..5
    assert window_labels(labels, 3, 1, "any").tolist() == [1, 1, 1, 0, 0, 1]
    assert window_labels(labels, 3, 1, "last").tolist() == [1, 0, 0, 0, 0, 1]
    assert window_labels(labels, 3, 2, "any").tolist() == [1, 1, 0]
    with pytest.raises(ValueError):
        window_labels(labels, 3, 1, "bogus")


# --- split / leakage ---------------------------------------------------------

def test_split_ranges_are_disjoint_and_separated_by_gap():
    f, y, names = _toy(n=1000)
    s = split_and_window(f, y, names, seq_len=10, gap=10, val_frac=0.1, test_frac=0.2)
    tr, va, te = (s.meta[k]["row_range"] for k in ("train", "val", "test"))
    assert tr[0] == 0 and te[1] == 1000
    assert va[0] - tr[1] == 10      # gap rows dropped between train and val
    assert te[0] - va[1] == 10      # gap rows dropped between val and test
    assert (tr[1] - tr[0]) + (va[1] - va[0]) + (te[1] - te[0]) + 20 == 1000


def test_no_window_crosses_a_split_boundary():
    f, y, names = _toy(n=1000)
    s = split_and_window(f, y, names, seq_len=10, stride=1, eval_stride=1, gap=10)
    for name, idx in (("train", s.idx_train), ("val", s.idx_val), ("test", s.idx_test)):
        lo, hi = s.meta[name]["row_range"]
        assert idx.min() >= lo
        assert idx.max() + 10 <= hi          # last window ends inside its own split
    # splits never share a row
    assert s.idx_train.max() + 10 <= s.idx_val.min()
    assert s.idx_val.max() + 10 <= s.idx_test.min()


def test_window_content_is_the_scaled_rows_it_claims_to_be():
    f, y, names = _toy(n=500)
    s = split_and_window(f, y, names, seq_len=8, gap=8)
    start = int(s.idx_test[3])
    expected = s.scaler.transform(f[start:start + 8])
    np.testing.assert_allclose(s.x_test[3], expected, rtol=1e-5, atol=1e-6)


def test_scaler_is_fitted_on_train_rows_only():
    f, y, names = _toy(n=1000)
    f = f.copy()
    f[-50:, 0] = 1e6                        # huge values only in the test period
    s = split_and_window(f, y, names, seq_len=10, gap=10, val_frac=0.1, test_frac=0.2)
    lo, hi = s.meta["train"]["row_range"]
    np.testing.assert_allclose(s.scaler.data_max_, f[lo:hi].max(axis=0))
    np.testing.assert_allclose(s.scaler.data_min_, f[lo:hi].min(axis=0))
    assert s.x_train.min() >= 0.0 and s.x_train.max() <= 1.0
    assert s.x_test.max() <= 1.0            # unseen extremes are clipped, not rescaled


def test_label_counts_and_fraud_events_in_meta():
    f, y, names = _toy(n=1000)
    s = split_and_window(f, y, names, seq_len=10, gap=10)
    total_rows = sum(s.meta[k]["fraud_rows"] for k in ("train", "val", "test"))
    assert total_rows <= y.sum()            # rows in the dropped gaps are excluded
    assert s.meta["train"]["fraud_windows"] == int(s.y_train.sum())
    assert s.y_train.shape[0] == s.x_train.shape[0]


def test_split_without_validation_set():
    f, y, names = _toy(n=600)
    s = split_and_window(f, y, names, seq_len=10, gap=10, val_frac=0.0, test_frac=0.2)
    assert s.x_val.shape == (0, 10, 3)
    assert s.meta["test"]["row_range"][1] == 600


def test_too_small_split_raises():
    f, y, names = _toy(n=60)
    with pytest.raises(ValueError):
        split_and_window(f, y, names, seq_len=24, gap=24)


def test_train_without_fraud_raises():
    f, y, names = _toy(n=1000)
    y = np.zeros_like(y)
    y[-5:] = 1                              # fraud only in the test period
    with pytest.raises(ValueError):
        split_and_window(f, y, names, seq_len=10, gap=10)


# --- config ------------------------------------------------------------------

@pytest.mark.parametrize("name", ["creditcard", "paysim", "paysim_by_destination"])
def test_shipped_configs_load_and_validate(name):
    cfg = load_config(os.path.join(ROOT, "configs", f"{name}.yaml"))
    assert cfg.name == name
    assert cfg.effective_gap >= cfg.seq_len - 1


def test_config_rejects_unknown_key_and_bad_values():
    base = dict(name="x", path="x.csv", label_col="y")
    DatasetConfig.from_dict(base)
    with pytest.raises(ValueError):
        DatasetConfig.from_dict({**base, "seqlen": 24})          # typo
    with pytest.raises(ValueError):
        DatasetConfig.from_dict({**base, "val_frac": 0.5, "test_frac": 0.6})
    with pytest.raises(ValueError):
        DatasetConfig.from_dict({**base, "label_mode": "first"})
    with pytest.raises(ValueError):
        DatasetConfig.from_dict({**base, "delta_time": True})    # needs time_col


# --- dataset preparation -----------------------------------------------------

def _creditcard_like(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"Time": np.sort(rng.integers(0, 100000, n)).astype(float)})
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(size=n)
    df["Amount"] = rng.exponential(50, n)
    df["Class"] = (rng.random(n) < 0.03).astype(int)
    return df


def test_creditcard_config_end_to_end():
    cfg = load_config(os.path.join(ROOT, "configs", "creditcard.yaml"))
    splits = load_dataset(cfg, df=_creditcard_like())
    assert splits.x_train.shape[1:] == (24, 30)          # V1..V28, Amount, delta_time
    assert splits.feature_names[-2:] == ["Amount", "delta_time"]
    assert "Time" not in splits.feature_names and "Class" not in splits.feature_names
    assert splits.x_train.min() >= 0.0 and splits.x_train.max() <= 1.0


def _paysim_like(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    types = rng.choice(["CASH_IN", "CASH_OUT", "PAYMENT", "TRANSFER"], n)
    return pd.DataFrame({
        "step": np.sort(rng.integers(1, 200, n)),
        "type": types,
        "amount": rng.exponential(1000, n),
        "nameOrig": [f"C{i}" for i in range(n)],
        "oldbalanceOrg": rng.exponential(5000, n),
        "newbalanceOrig": rng.exponential(5000, n),
        "nameDest": [f"M{i}" for i in range(n)],
        "oldbalanceDest": rng.exponential(5000, n),
        "newbalanceDest": rng.exponential(5000, n),
        "isFraud": (rng.random(n) < 0.03).astype(int),
        "isFlaggedFraud": np.zeros(n, dtype=int),
    })


def test_paysim_config_end_to_end():
    cfg = load_config(os.path.join(ROOT, "configs", "paysim.yaml"))
    features, labels, names = prepare_dataframe(_paysim_like(), cfg)
    for banned in ("nameOrig", "nameDest", "isFlaggedFraud", "isFraud", "step", "type"):
        assert banned not in names
    assert {"type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"} <= set(names)
    assert "delta_time" in names
    assert features.shape == (3000, len(names)) and labels.shape == (3000,)
    splits = load_dataset(cfg, df=_paysim_like())
    assert splits.x_train.shape[1] == 24


def test_log1p_is_applied_to_configured_columns():
    cfg = DatasetConfig(name="t", path="t.csv", label_col="y", log1p_cols=["a"])
    df = pd.DataFrame({"a": [0.0, 1.0, 9.0], "b": [5.0, 6.0, 7.0], "y": [0, 1, 0]})
    features, _, names = prepare_dataframe(df, cfg)
    np.testing.assert_allclose(features[:, names.index("a")], np.log1p([0.0, 1.0, 9.0]))
    np.testing.assert_allclose(features[:, names.index("b")], [5.0, 6.0, 7.0])


def test_unlisted_text_column_is_an_error_not_silently_dropped():
    cfg = DatasetConfig(name="t", path="t.csv", label_col="y")
    df = pd.DataFrame({"a": [1.0, 2.0], "who": ["x", "y"], "y": [0, 1]})
    with pytest.raises(ValueError, match="who"):
        prepare_dataframe(df, cfg)


def test_missing_configured_column_and_non_binary_label_are_errors():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "y": [0, 1, 0]})
    with pytest.raises(ValueError, match="nope"):
        prepare_dataframe(df, DatasetConfig(name="t", path="t", label_col="y", log1p_cols=["nope"]))
    df_bad = df.assign(y=[0, 2, 1])
    with pytest.raises(ValueError, match="binary"):
        prepare_dataframe(df_bad, DatasetConfig(name="t", path="t", label_col="y"))


def test_unknown_one_hot_category_is_an_error():
    cfg = DatasetConfig(name="t", path="t", label_col="y", one_hot={"c": ["A", "B"]})
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "c": ["A", "B", "Z"], "y": [0, 1, 0]})
    with pytest.raises(ValueError, match="Z"):
        prepare_dataframe(df, cfg)


def test_rows_are_sorted_by_time_with_stable_ties():
    cfg = DatasetConfig(name="t", path="t", label_col="y", time_col="t")
    df = pd.DataFrame({
        "t": [2, 1, 2, 1], "a": [10.0, 20.0, 30.0, 40.0], "y": [0, 0, 0, 1],
    })
    features, labels, names = prepare_dataframe(df, cfg)
    assert features[:, 0].tolist() == [20.0, 40.0, 10.0, 30.0]   # ties keep file order
    assert labels.tolist() == [0, 1, 0, 0]


def test_per_row_labels_in_training_windows_match_window_labels():
    rng = np.random.default_rng(0)
    n = 400
    feats = rng.random((n, 3))
    labels = np.zeros(n, dtype=int)
    labels[[50, 51, 200, 300]] = 1
    sp = split_and_window(feats, labels, ["a", "b", "c"], seq_len=10, gap=10, val_frac=0.1, test_frac=0.2)
    assert sp.s_train.shape == (len(sp.x_train), 10)
    np.testing.assert_array_equal(sp.s_train.max(axis=1).astype(int), sp.y_train)
    lo, hi = sp.meta["train"]["row_range"]
    assert int(sp.s_train[0].sum()) == int(labels[lo:lo + 10].sum())


# ---------------------------------------------------------------- grouped windows (per-account sequences)
# Rules: windows stay inside one group; the label is the LAST row's label; a window belongs to the split
# that holds its last row; its earlier rows are history and may come from before the split start.

NAMES3 = ["a", "b", "c"]


def _grouped_data(n=1500, n_groups=40, seed=0):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, n_groups, size=n)
    feats = rng.random((n, 3))
    feats[:, 0] = groups                       # lets the tests see which group a window came from
    labels = (rng.random(n) < 0.05).astype(int)
    labels[:60] = (rng.random(60) < 0.3).astype(int)    # fraud inside the training part for sure
    return feats, labels, groups


def _split(feats, labels, groups, **kw):
    kw.setdefault("seq_len", 5)
    kw.setdefault("gap", 5)
    return split_and_window(feats, labels, NAMES3, groups=groups, label_mode="last", **kw)


def test_grouped_needs_label_mode_last_and_matching_length():
    feats, labels, groups = _grouped_data()
    with pytest.raises(ValueError):
        split_and_window(feats, labels, NAMES3, seq_len=5, gap=5, groups=groups, label_mode="any")
    with pytest.raises(ValueError):
        _split(feats, labels, groups[:-1])
    with pytest.raises(ValueError):
        DatasetConfig(name="t", path="t.csv", label_col="y", group_col="g", label_mode="any")


def test_grouped_with_one_group_equals_ungrouped_in_train_and_scores_every_later_row():
    feats, labels, _ = _grouped_data()
    one = np.zeros(len(feats), dtype=int)
    plain = split_and_window(feats, labels, NAMES3, seq_len=8, gap=8, label_mode="last")
    grp = _split(feats, labels, one, seq_len=8, gap=8)
    for attr in ("x_train", "y_train", "s_train"):
        np.testing.assert_array_equal(getattr(plain, attr), getattr(grp, attr), err_msg=attr)
    # with history, every row of val / test (not only those 7 rows after the boundary) is the last row of a window
    lo, hi = grp.meta["val"]["row_range"]
    np.testing.assert_array_equal(grp.idx_val, np.arange(lo, hi))
    lo, hi = grp.meta["test"]["row_range"]
    np.testing.assert_array_equal(grp.idx_test, np.arange(lo, hi))


def test_grouped_windows_never_mix_groups_and_follow_time():
    feats, labels, groups = _grouped_data()
    sp = _split(feats, labels, groups)
    assert sp.meta["grouped"] is True
    for name, x in (("train", sp.x_train), ("val", sp.x_val), ("test", sp.x_test)):
        assert len(x) > 0, name
        assert np.all(x[:, :, 0].max(axis=1) - x[:, :, 0].min(axis=1) == 0), name   # one group per window
    # a window is the 5 consecutive rows OF ITS GROUP that end at idx (the "last row")
    scaled = sp.scaler.transform(feats)
    for idx, x in ((sp.idx_train, sp.x_train), (sp.idx_val, sp.x_val), (sp.idx_test, sp.x_test)):
        for last, w in list(zip(idx, x))[:40]:
            rows = np.flatnonzero(groups[: last + 1] == groups[last])
            assert rows[-1] == last and len(rows) >= 5
            np.testing.assert_allclose(w, scaled[rows[-5:]], atol=1e-6)    # exactly those rows, in time order


def test_grouped_last_rows_stay_inside_their_split_and_the_label_is_the_last_rows():
    feats, labels, groups = _grouped_data()
    sp = _split(feats, labels, groups)
    rng = {k: sp.meta[k]["row_range"] for k in ("train", "val", "test")}
    for name, idx, y in (("train", sp.idx_train, sp.y_train), ("val", sp.idx_val, sp.y_val),
                         ("test", sp.idx_test, sp.y_test)):
        lo, hi = rng[name]
        assert idx.min() >= lo and idx.max() < hi, name
        np.testing.assert_array_equal(y, labels[idx])                     # label = the scored row's label
    assert rng["train"][1] + 5 <= rng["val"][0] and rng["val"][1] + 5 <= rng["test"][0]


def test_grouped_history_may_cross_the_split_boundary_but_never_the_future():
    feats = np.arange(300, dtype=float).reshape(-1, 1).repeat(2, axis=1)
    feats[:, 1] = np.arange(300)                           # column 1 = absolute row id
    groups = np.zeros(300, dtype=int)
    labels = np.zeros(300, dtype=int)
    labels[[10, 250]] = 1
    sp = split_and_window(feats, labels, ["a", "b"], seq_len=5, gap=5, val_frac=0.0, test_frac=0.3,
                          groups=groups, label_mode="last")
    t_lo, _ = sp.meta["test"]["row_range"]
    assert sp.idx_test.min() == t_lo                       # the very first test row is scored ...
    expected = sp.scaler.transform(feats)[t_lo - 4:t_lo + 1]
    np.testing.assert_allclose(sp.x_test[0], expected, atol=1e-6)   # ... with 4 rows of history from before the split
    assert np.all(sp.idx_test <= 299)                      # and no window ever reaches past its own last row


def test_grouped_scaler_never_sees_validation_or_test_rows():
    feats, labels, groups = _grouped_data()
    feats[1100:, 1] += 100.0                               # late rows far outside the training range
    sp = _split(feats, labels, groups)
    assert sp.scaler.data_max_[1] < 2.0
    assert sp.x_test[:, :, 1].max() <= 1.0 + 1e-6          # clipped to the training range


def test_grouped_short_groups_give_no_windows_and_stride_counts_per_group():
    feats = np.arange(60, dtype=float).reshape(-1, 1).repeat(2, axis=1)
    groups = np.array([0] * 30 + [1] * 3 + [2] * 27)        # group 1 is shorter than seq_len
    labels = np.zeros(60, dtype=int)
    labels[10] = 1
    kw = dict(seq_len=5, gap=5, val_frac=0.0, test_frac=0.3, groups=groups, label_mode="last")
    sp = split_and_window(feats, labels, ["a", "b"], **kw)
    assert not np.isin(sp.idx_train, [30, 31, 32]).any()
    s2 = split_and_window(feats, labels, ["a", "b"], stride=3, **kw)
    starts = s2.idx_train - 4                               # idx is the last row; the window starts 4 rows earlier
    assert np.all(starts[starts < 30] % 3 == 0)             # stride counted from the group's first row


def test_grouped_per_row_flags_match_window_labels():
    feats, labels, groups = _grouped_data()
    sp = _split(feats, labels, groups)
    np.testing.assert_array_equal(sp.s_train[:, -1].astype(int), sp.y_train)


def test_load_dataset_uses_group_col_from_the_config():
    from src.data_loader import load_dataset

    rng = np.random.default_rng(1)
    n = 1200
    df = pd.DataFrame({
        "t": np.sort(rng.integers(0, 400, n)), "acct": rng.integers(0, 20, n).astype(str),
        "x1": rng.random(n), "x2": rng.random(n), "y": (rng.random(n) < 0.05).astype(int),
    })
    df.loc[:30, "y"] = (rng.random(31) < 0.3).astype(int)
    cfg = DatasetConfig(name="toy", path="x.csv", label_col="y", time_col="t", group_col="acct",
                        drop_cols=["acct"], seq_len=4, val_frac=0.1, test_frac=0.2, label_mode="last")
    sp = load_dataset(cfg, df=df)
    assert sp.meta["grouped"] is True and sp.feature_names == ["x1", "x2"]
    assert len(sp.x_val) > 0 and len(sp.x_test) > 0
    with pytest.raises(ValueError):
        load_dataset(DatasetConfig(name="toy", path="x.csv", label_col="y", time_col="t",
                                   group_col="missing", seq_len=4, label_mode="last"), df=df)


def test_paysim_by_destination_config_end_to_end():
    cfg = load_config(os.path.join(ROOT, "configs", "paysim_by_destination.yaml"))
    assert cfg.group_col == "nameDest" and "nameDest" in cfg.drop_cols and cfg.label_mode == "last"
    df = _paysim_like(6000)
    df["nameDest"] = [f"C{i}" for i in np.random.default_rng(3).integers(0, 150, len(df))]   # accounts repeat
    df.loc[:30, "isFraud"] = (np.random.default_rng(4).random(31) < 0.3).astype(int)
    splits = load_dataset(cfg, df=df)
    assert splits.x_train.shape[1] == cfg.seq_len and splits.meta["grouped"] is True
    assert "nameDest" not in splits.feature_names and int(splits.y_train.sum()) > 0
    assert len(splits.x_val) > 0 and len(splits.x_test) > 0       # history makes eval windows plentiful


def test_delta_time_is_measured_per_group_when_group_col_is_set():
    df = pd.DataFrame({
        "t": [1, 1, 4, 6, 9, 9], "acct": ["a", "b", "a", "b", "a", "b"],
        "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "y": [0, 0, 1, 0, 0, 1],
    })
    base = dict(name="t", path="t.csv", label_col="y", time_col="t", delta_time=True, drop_cols=["acct"])
    f_grp, _, names = prepare_dataframe(df, DatasetConfig(group_col="acct", label_mode="last", **base))
    f_all, _, _ = prepare_dataframe(df, DatasetConfig(**base))
    j = names.index("delta_time")
    np.testing.assert_allclose(f_grp[:, j], np.log1p([0, 0, 3, 5, 5, 3]))     # to the same account's previous row
    np.testing.assert_allclose(f_all[:, j], np.log1p([0, 0, 3, 2, 3, 0]))     # global previous row
