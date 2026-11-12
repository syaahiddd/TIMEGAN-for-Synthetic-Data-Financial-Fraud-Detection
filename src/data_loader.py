"""
Data preprocessing and sequence windowing pipeline for TimeGAN.
Handles MinMax feature scaling, rolling-window tensor construction, 
synthetic-to-original scale inversions, and dynamic financial fraud dataset ingestion.
"""

import dataclasses
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler

from src.config import DatasetConfig, VALID_LABEL_MODES


class FinancialTimeSeriesLoader:
    """
    Transforms tabular transaction records into 3D sequential tensors (N, T, D) for TimeGAN.
    """

    def __init__(self, seq_len: int = 24, scaler_range: Tuple[float, float] = (0.0, 1.0)):
        self.seq_len = seq_len
        self.scaler = MinMaxScaler(feature_range=scaler_range)
        self.feature_names: Optional[List[str]] = None

    def fit_transform_tabular(self, df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
        self.feature_names = feature_cols
        data_matrix = df[feature_cols].values.astype(np.float32)
        scaled_data = self.scaler.fit_transform(data_matrix)
        return scaled_data

    def transform_tabular(self, df: pd.DataFrame) -> np.ndarray:
        if self.feature_names is None:
            raise ValueError("Scaler has not been fitted yet. Call fit_transform_tabular first.")
        data_matrix = df[self.feature_names].values.astype(np.float32)
        return self.scaler.transform(data_matrix)

    def inverse_transform_sequences(self, sequences: np.ndarray) -> np.ndarray:
        if self.feature_names is None:
            raise ValueError("Scaler has not been fitted yet.")
        n_samples, t_steps, n_feats = sequences.shape
        reshaped = sequences.reshape(-1, n_feats)
        denorm = self.scaler.inverse_transform(reshaped)
        return denorm.reshape(n_samples, t_steps, n_feats)

    def build_sliding_windows(self, scaled_array: np.ndarray, stride: int = 1) -> np.ndarray:
        return build_windows(scaled_array, self.seq_len, stride)


# ---------------------------------------------------------------------------
# Config-driven, leakage-safe pipeline (use this for all experiments)
# ---------------------------------------------------------------------------

def build_windows(array: np.ndarray, seq_len: int, stride: int = 1) -> np.ndarray:
    """(n_rows, D) -> (N, seq_len, D) overlapping windows, as float32."""
    if array.ndim != 2:
        raise ValueError(f"expected a 2D array (rows, features), got shape {array.shape}")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if array.shape[0] < seq_len:
        raise ValueError(
            f"Dataset length ({array.shape[0]}) is shorter than window length ({seq_len})."
        )
    view = sliding_window_view(array, window_shape=seq_len, axis=0)  # (N, D, T)
    return np.ascontiguousarray(view[::stride].transpose(0, 2, 1), dtype=np.float32)


def window_labels(
    row_labels: np.ndarray, seq_len: int, stride: int = 1, mode: str = "any"
) -> np.ndarray:
    """One label per window: 'any' = fraud if any row is fraud, 'last' = label of the last row."""
    if mode not in VALID_LABEL_MODES:
        raise ValueError(f"mode must be one of {VALID_LABEL_MODES}, got {mode!r}")
    view = sliding_window_view(np.asarray(row_labels), window_shape=seq_len)[::stride]
    if mode == "any":
        return view.max(axis=1).astype(int)
    return view[:, -1].astype(int)


def _grouped_windows(
    x_rows: np.ndarray, y_rows: np.ndarray, codes: np.ndarray, row_ids: np.ndarray,
    seq_len: int, stride: int, first_last_id: int = 0,
):
    """
    Sliding windows that stay inside one group (for example one account). Rows of a group are
    taken in ``row_ids`` order, so windows follow time. Groups shorter than ``seq_len`` give no
    window. ``stride`` counts from the first row of each group. Only windows whose LAST row id is
    >= ``first_last_id`` are kept (the earlier rows of such a window are history). Returns the
    windows (N, seq_len, D), per-row labels (N, seq_len) and the row id of each window's last row.
    """
    n, d = x_rows.shape
    if n < seq_len:
        return (np.zeros((0, seq_len, d), dtype=np.float32), np.zeros((0, seq_len), dtype=np.float32),
                np.zeros(0, dtype=int))
    order = np.lexsort((row_ids, codes))              # group first, then time order inside a group
    xs, ys, gs, ids = x_rows[order], y_rows[order], codes[order], row_ids[order]
    m = n - seq_len + 1
    same_group = gs[:m] == gs[seq_len - 1:]           # sorted by group: equal ends => all equal
    first_of_group = np.r_[True, gs[1:] != gs[:-1]]
    group_start = np.maximum.accumulate(np.where(first_of_group, np.arange(n), 0))
    pos_in_group = np.arange(n) - group_start
    starts = np.flatnonzero(same_group & (pos_in_group[:m] % stride == 0))
    starts = starts[ids[starts + seq_len - 1] >= first_last_id]
    x = np.ascontiguousarray(
        sliding_window_view(xs, window_shape=seq_len, axis=0)[starts].transpose(0, 2, 1), dtype=np.float32)
    s = np.ascontiguousarray(sliding_window_view(ys, window_shape=seq_len)[starts], dtype=np.float32)
    return x, s, ids[starts + seq_len - 1]


@dataclass
class WindowedSplits:
    """Train / validation / test windows produced by :func:`split_and_window`."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    idx_train: np.ndarray  # absolute start-row index of every window (for tracing/tests)
    idx_val: np.ndarray
    idx_test: np.ndarray
    scaler: MinMaxScaler   # fitted on training rows only
    feature_names: List[str]
    meta: Dict[str, Any] = field(default_factory=dict)
    # Per-row fraud flags inside every training window, shape (N, seq_len): lets the GAN be
    # conditioned on *which* row is fraud instead of a single window label.
    s_train: Optional[np.ndarray] = None

    def summary(self) -> str:
        lines = [f"{'split':<6} {'rows':>9} {'fraud rows':>11} {'windows':>9} {'fraud win.':>11}"]
        for name in ("train", "val", "test"):
            m = self.meta[name]
            lines.append(
                f"{name:<6} {m['rows']:>9} {m['fraud_rows']:>11} "
                f"{m['windows']:>9} {m['fraud_windows']:>11}"
            )
        lines.append(f"gap={self.meta['gap']} rows between splits, label_mode={self.meta['label_mode']}")
        return "\n".join(lines)

    def save_scaler(self, path: str) -> None:
        import joblib  # installed with scikit-learn

        joblib.dump({"scaler": self.scaler, "feature_names": self.feature_names}, path)


def split_and_window(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: List[str],
    seq_len: int = 24,
    stride: int = 1,
    eval_stride: int = 1,
    gap: Optional[int] = None,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    label_mode: str = "any",
    scaler_range: Tuple[float, float] = (0.0, 1.0),
    groups: Optional[np.ndarray] = None,
) -> WindowedSplits:
    """
    Chronological train/val/test split with no leakage between splits.

    * Rows are split in time order: [train | gap | val | gap | test]. The gap rows are
      discarded so that no train row is adjacent to a val/test row.
    * The MinMax scaler is fitted on the training rows only. Val/test values outside the
      training range are clipped to the scaler range.
    * Windows are built inside each split separately, so no window ever spans two splits.
    * ``features`` must already be in chronological order.
    * ``groups`` (optional, one value per row, e.g. an account ID): windows are then built
      inside each group in time order, never across groups, and the window label is the label of
      its LAST row (``label_mode`` must be "last"). A window belongs to the split that holds its
      last row. Its earlier rows are the account's history and may lie before the split start
      (in an earlier split or in a gap), exactly as in production, where a transaction is scored
      with the account's past. A window's label therefore never depends on past fraud rows.
      ``idx_*`` then hold the row index of each window's last row. The scaler still sees only
      training rows.
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if features.ndim != 2:
        raise ValueError(f"features must be 2D (rows, features), got shape {features.shape}")
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same number of rows")
    if len(feature_names) != features.shape[1]:
        raise ValueError("feature_names must match the number of feature columns")

    gap = seq_len if gap is None else int(gap)
    n = len(features)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    n_gaps = 2 if n_val > 0 else 1
    n_train = n - n_val - n_test - n_gaps * gap

    for split_name, size, required in (
        ("train", n_train, True),
        ("val", n_val, n_val > 0),
        ("test", n_test, True),
    ):
        if required and size < seq_len:
            raise ValueError(
                f"{split_name} split has {size} rows, fewer than seq_len={seq_len} "
                f"(n={n}, gap={gap}). Use more rows, smaller fractions or a smaller gap."
            )

    train_rng = (0, n_train)
    cursor = n_train + gap
    if n_val > 0:
        val_rng = (cursor, cursor + n_val)
        cursor += n_val + gap
    else:
        val_rng = (cursor, cursor)
    test_rng = (cursor, n)

    codes = None
    scaled_all = None
    if groups is not None:
        if len(groups) != n:
            raise ValueError("groups must have one value per row")
        if label_mode != "last":
            raise ValueError("with groups the window label must be the last row's label: label_mode='last'")
        codes = pd.factorize(np.asarray(groups))[0]

    scaler = MinMaxScaler(feature_range=scaler_range, clip=True)
    scaler.fit(features[train_rng[0]:train_rng[1]])
    if codes is not None:
        scaled_all = scaler.transform(features).astype(np.float32)   # clipped to the train range

    d = features.shape[1]
    meta: Dict[str, Any] = {"gap": gap, "label_mode": label_mode, "seq_len": seq_len, "n_rows": n,
                            "grouped": groups is not None}

    def _make(split_name: str, rng: Tuple[int, int], split_stride: int):
        lo, hi = rng
        if hi - lo < seq_len:
            x = np.zeros((0, seq_len, d), dtype=np.float32)
            y = np.zeros(0, dtype=int)
            idx = np.zeros(0, dtype=int)
            s = np.zeros((0, seq_len), dtype=np.float32)
        elif codes is None:
            x = build_windows(scaler.transform(features[lo:hi]), seq_len, split_stride)
            y = window_labels(labels[lo:hi], seq_len, split_stride, label_mode)
            idx = lo + np.arange(len(x)) * split_stride
            s = np.ascontiguousarray(
                sliding_window_view(labels[lo:hi], window_shape=seq_len)[::split_stride], dtype=np.float32)
        else:
            # rows [0, hi) give the history; only windows whose last row is in [lo, hi) are kept
            x, s, idx = _grouped_windows(scaled_all[:hi], labels[:hi], codes[:hi], np.arange(hi),
                                         seq_len, split_stride, first_last_id=lo)
            y = s[:, -1].astype(int)
        meta[split_name] = {
            "row_range": (lo, hi),
            "rows": hi - lo,
            "fraud_rows": int(labels[lo:hi].sum()),
            "windows": int(len(x)),
            "fraud_windows": int(y.sum()),
        }
        return x, y, idx, s

    x_tr, y_tr, i_tr, s_tr = _make("train", train_rng, stride)
    x_va, y_va, i_va, _ = _make("val", val_rng, eval_stride)
    x_te, y_te, i_te, _ = _make("test", test_rng, eval_stride)

    if meta["train"]["fraud_rows"] == 0:
        raise ValueError("the training split contains no fraud rows; cannot train a fraud model")
    if len(x_tr) == 0 or int(y_tr.sum()) == 0:
        raise ValueError("the training split has no fraud windows (with groups: too few fraud rows sit in "
                         "groups of at least seq_len rows); lower seq_len or use another grouping")
    for split_name in ("val", "test"):
        if meta[split_name]["rows"] > 0 and meta[split_name]["fraud_rows"] == 0:
            warnings.warn(f"the {split_name} split contains no fraud rows; fraud metrics are undefined")

    return WindowedSplits(
        x_train=x_tr, y_train=y_tr, x_val=x_va, y_val=y_va, x_test=x_te, y_test=y_te,
        idx_train=i_tr, idx_val=i_va, idx_test=i_te,
        scaler=scaler, feature_names=list(feature_names), meta=meta, s_train=s_tr,
    )


def prepare_dataframe(
    df: pd.DataFrame, cfg: DatasetConfig, return_groups: bool = False
):
    """
    Apply a dataset config to a raw DataFrame.

    Order of operations: sort by time (stable) -> keep first ``max_rows`` -> delta_time ->
    log1p -> one-hot -> drop -> select numeric features. Nothing here learns statistics from
    the data (scaling happens later, on the training split only).

    Returns ``(features, labels, feature_names)`` with rows in chronological order, plus the
    group value of every row (4th element) when ``return_groups`` is True.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    needed = (
        [cfg.label_col]
        + ([cfg.time_col] if cfg.time_col else [])
        + list(cfg.log1p_cols) + list(cfg.one_hot) + list(cfg.drop_cols)
        + ([cfg.group_col] if cfg.group_col else [])
    )
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            f"config {cfg.name!r} refers to columns not in the data: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    label_values = pd.to_numeric(df[cfg.label_col], errors="coerce")
    if label_values.isna().any():
        raise ValueError(f"label column {cfg.label_col!r} contains missing or non-numeric values")
    if not set(np.unique(label_values)) <= {0, 1}:
        raise ValueError(f"label column {cfg.label_col!r} must be binary 0/1")

    if cfg.time_col:
        df = df.sort_values(cfg.time_col, kind="stable").reset_index(drop=True)
    if cfg.max_rows is not None:
        df = df.iloc[: cfg.max_rows].reset_index(drop=True)

    if cfg.delta_time:
        # with groups (accounts) the gap is measured to the same account's previous row
        diff = (df.groupby(cfg.group_col, sort=False)[cfg.time_col].diff() if cfg.group_col
                else df[cfg.time_col].diff())
        df["delta_time"] = np.log1p(diff.fillna(0.0).clip(lower=0))

    for col in cfg.log1p_cols:
        df[col] = np.log1p(df[col].clip(lower=0))

    for col, categories in cfg.one_hot.items():
        observed = set(df[col].astype(str).unique())
        cats = [str(c) for c in categories] if categories else sorted(observed)
        unknown = sorted(observed - set(cats))
        if unknown:
            raise ValueError(
                f"column {col!r} has categories {unknown} that are not listed in the config"
            )
        for cat in cats:
            df[f"{col}_{cat}"] = (df[col].astype(str) == cat).astype(float)

    excluded = {cfg.label_col, *cfg.drop_cols, *cfg.one_hot}
    if cfg.time_col:
        excluded.add(cfg.time_col)
    feature_names = [c for c in df.columns if c not in excluded]

    non_numeric = [c for c in feature_names if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"non-numeric columns {non_numeric} would be silently dropped; "
            "add them to drop_cols or one_hot in the config"
        )

    features = df[feature_names].to_numpy(dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("features contain NaN or infinite values; clean the data first")
    labels = df[cfg.label_col].to_numpy().astype(int)
    if return_groups:
        if not cfg.group_col:
            raise ValueError("return_groups=True needs group_col in the config")
        return features, labels, feature_names, df[cfg.group_col].to_numpy()
    return features, labels, feature_names


def load_dataset(
    cfg: DatasetConfig, data_root: str = ".", df: Optional[pd.DataFrame] = None
) -> WindowedSplits:
    """Read the CSV named in ``cfg`` (or use ``df``), prepare it and return leakage-safe splits."""
    if df is None:
        import os

        path = os.path.join(data_root, cfg.path)
        header = [str(c).strip() for c in pd.read_csv(path, nrows=0).columns]
        absent = [c for c in cfg.drop_cols if c not in header]
        if absent:
            raise ValueError(f"config {cfg.name!r}: drop_cols {absent} are not in the CSV columns {header}")
        # never load columns that are dropped anyway (e.g. 6M unique sender IDs); keep the group column
        skip = {c for c in cfg.drop_cols if c != cfg.group_col}
        df = pd.read_csv(path, usecols=lambda c: str(c).strip() not in skip)
        cfg = dataclasses.replace(cfg, drop_cols=[c for c in cfg.drop_cols if c not in skip])
    if cfg.group_col:
        features, labels, feature_names, groups = prepare_dataframe(df, cfg, return_groups=True)
    else:
        (features, labels, feature_names), groups = prepare_dataframe(df, cfg), None
    return split_and_window(
        features, labels, feature_names, groups=groups,
        seq_len=cfg.seq_len, stride=cfg.stride, eval_stride=cfg.eval_stride,
        gap=cfg.gap, val_frac=cfg.val_frac, test_frac=cfg.test_frac,
        label_mode=cfg.label_mode,
    )


# ---------------------------------------------------------------------------
# Legacy single-dataset loader (kept for the existing notebook).
# WARNING: it fits the scaler on the full dataset and does not split; prefer
# load_dataset() / split_and_window() for any reported result.
# ---------------------------------------------------------------------------

def load_and_preprocess_creditcard(
    csv_path: str,
    seq_len: int = 24,
    stride: int = 1,
    subsample_limit: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, FinancialTimeSeriesLoader]:
    """
    Dynamically ingests financial tabular data, detects target and temporal columns,
    engineers delta_time, normalizes features, and extracts 3D sliding window tensors.
    """
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)

    # 1. Clean whitespace from all column names
    df.columns = [str(c).strip() for c in df.columns]

    # 2. Dynamic Target Column Detection
    possible_target_names = ["class", "isfraud", "fraud", "label", "target"]
    target_col = None
    for col in df.columns:
        if col.lower() in possible_target_names:
            target_col = col
            break

    # Fallback: if no named match, treat the last column as target
    if target_col is None:
        target_col = df.columns[-1]
        print(f"-> Notice: Target column not explicitly named. Falling back to last column: '{target_col}'")
    else:
        print(f"-> Detected Target Column: '{target_col}'")

    # 3. Dynamic Time Column Detection & Sorting
    time_col = None
    for col in df.columns:
        if col.lower() in ["time", "step", "timestamp", "date"]:
            time_col = col
            break

    if time_col is not None:
        print(f"-> Detected Temporal Index: '{time_col}'. Sorting events chronologically...")
        df = df.sort_values(by=time_col).reset_index(drop=True)
        # Engineer delta_time
        df["delta_time"] = df[time_col].diff().fillna(0.0)
    else:
        print("-> Notice: No explicit Time column found. Assuming chronological row order and computing pseudo-step...")
        df["delta_time"] = 1.0

    # 4. Optional Subsampling
    if subsample_limit and len(df) > subsample_limit:
        print(f"-> Subsampling to first {subsample_limit} continuous temporal events...")
        df = df.iloc[:subsample_limit].reset_index(drop=True)

    # 5. Dynamic Feature Selection (exclude target and original raw timestamp)
    cols_to_exclude = {target_col}
    if time_col is not None:
        cols_to_exclude.add(time_col)

    candidate_features = [c for c in df.columns if c not in cols_to_exclude]

    # Prioritize PCA / V-features, Amount, and delta_time; retain all numeric columns
    numeric_features = df[candidate_features].select_dtypes(include=[np.number]).columns.tolist()
    print(f"-> Modeled Feature Columns ({len(numeric_features)}): {numeric_features}")

    # 6. Extract target values and verify binary format
    targets = df[target_col].values.astype(int)

    # 7. Scale features to [0, 1]
    loader = FinancialTimeSeriesLoader(seq_len=seq_len, scaler_range=(0.0, 1.0))
    scaled_matrix = loader.fit_transform_tabular(df, feature_cols=numeric_features)

    # 8. Construct 3D Sliding Windows
    sequences = loader.build_sliding_windows(scaled_matrix, stride=stride)

    # Window labels: label sequence as fraud (1) if any transaction within the window is fraud
    window_labels = []
    for i in range(0, len(targets) - seq_len + 1, stride):
        window_labels.append(int(np.any(targets[i : i + seq_len] == 1)))
    window_labels = np.array(window_labels, dtype=int)

    print(f"\n[Summary] 3D Tensor Shape: {sequences.shape} (N_Samples, Seq_Len, Features)")
    print(f"[Summary] Target Balance: Normal Windows = {np.sum(window_labels == 0)}, Fraud Windows = {np.sum(window_labels == 1)}")

    return sequences, window_labels, loader


if __name__ == "__main__":
    print("Executing dynamic data loader module test...")
    # Self-test using mock data with unconventional column naming
    mock_df = pd.DataFrame({
        "timestamp": np.arange(100),
        "feat_a": np.random.randn(100),
        "feat_b": np.random.randn(100),
        "fraud_flag": (np.random.rand(100) > 0.9).astype(int)
    })
    mock_df.to_csv("test_mock.csv", index=False)

    seqs, lbls, ldr = load_and_preprocess_creditcard("test_mock.csv", seq_len=12, stride=1)
    print("Module test completed successfully.")
    import os
    if os.path.exists("test_mock.csv"):
        os.remove("test_mock.csv")