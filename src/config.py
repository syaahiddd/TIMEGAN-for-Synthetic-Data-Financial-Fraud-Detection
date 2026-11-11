"""
Dataset configuration for the TimeGAN fraud pipeline.

One YAML file per dataset (see ``configs/``) describes everything that differs
between datasets: file path, label/time columns, feature engineering and the
windowing/split settings. All pipeline code (split, train, evaluate) reads a
``DatasetConfig`` and contains no dataset-specific logic, so the same code and
the same evaluation protocol run on every dataset.
"""

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

import yaml

VALID_LABEL_MODES = ("any", "last")


@dataclass
class DatasetConfig:
    # --- data source -------------------------------------------------------
    name: str
    path: str                       # CSV path, relative to the project root
    label_col: str                  # binary fraud label (0/1)
    time_col: Optional[str] = None  # sort key; None keeps file order
    group_col: Optional[str] = None  # build windows inside each group (e.g. an account ID), in time order;
                                     # also list it in drop_cols if it is not numeric

    # --- feature engineering ----------------------------------------------
    delta_time: bool = False        # add log1p(diff(time_col)) as a feature
    drop_cols: List[str] = field(default_factory=list)
    log1p_cols: List[str] = field(default_factory=list)
    # column -> list of categories to one-hot encode (empty list = use the
    # sorted unique values found in the file)
    one_hot: Dict[str, List[str]] = field(default_factory=dict)
    max_rows: Optional[int] = None  # keep the first N rows after sorting

    # --- windowing and splitting ------------------------------------------
    seq_len: int = 24
    stride: int = 1                 # stride for the training windows
    eval_stride: int = 1            # stride for validation / test windows
    gap: Optional[int] = None       # rows dropped between splits (None = seq_len)
    val_frac: float = 0.1
    test_frac: float = 0.2
    label_mode: str = "any"         # window is fraud if "any" row / the "last" row is

    notes: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.name:
            raise ValueError("config: 'name' must be a non-empty string")
        if not self.path:
            raise ValueError("config: 'path' must be a non-empty string")
        if not self.label_col:
            raise ValueError("config: 'label_col' must be a non-empty string")
        if self.label_mode not in VALID_LABEL_MODES:
            raise ValueError(
                f"config: label_mode must be one of {VALID_LABEL_MODES}, got {self.label_mode!r}"
            )
        if self.seq_len < 2:
            raise ValueError("config: seq_len must be >= 2")
        if self.stride < 1 or self.eval_stride < 1:
            raise ValueError("config: stride and eval_stride must be >= 1")
        if self.gap is not None and self.gap < 0:
            raise ValueError("config: gap must be >= 0 (or null for seq_len)")
        if not 0.0 <= self.val_frac < 1.0:
            raise ValueError("config: val_frac must be in [0, 1)")
        if not 0.0 < self.test_frac < 1.0:
            raise ValueError("config: test_frac must be in (0, 1)")
        if self.val_frac + self.test_frac >= 1.0:
            raise ValueError("config: val_frac + test_frac must be < 1")
        if self.group_col and self.label_mode != "last":
            raise ValueError("config: group_col needs label_mode: last (history rows may come from before the split)")
        if self.delta_time and not self.time_col:
            raise ValueError("config: delta_time requires time_col")
        if self.max_rows is not None and self.max_rows < self.seq_len:
            raise ValueError("config: max_rows must be >= seq_len")

    @property
    def effective_gap(self) -> int:
        return self.seq_len if self.gap is None else self.gap

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetConfig":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"config: unknown key(s) {unknown}. Valid keys: {sorted(known)}"
            )
        return cls(**data)


def load_config(path: str) -> DatasetConfig:
    """Load and validate a dataset config from a YAML file."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config file {path!r} must contain a YAML mapping")
    return DatasetConfig.from_dict(data)
