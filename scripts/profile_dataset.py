"""
Print a short text profile of a transaction CSV so the windowing unit can be chosen from facts:
size, fraud rate, how often each ID column repeats (can we build per-account sequences?), and
how fraud is spread over IDs / types / time. Prints only aggregate numbers, never raw rows.

    python scripts/profile_dataset.py --csv data/raw/PS_20174392719_1491204439457_log.csv \
        --label-col isFraud --time-col step --id-cols nameOrig nameDest --type-col type
"""

import argparse

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--label-col", required=True)
    p.add_argument("--time-col", default=None)
    p.add_argument("--id-cols", nargs="*", default=[])
    p.add_argument("--type-col", default=None)
    p.add_argument("--seq-len", type=int, default=24)
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    y = df[a.label_col].astype(int)
    print(f"rows: {len(df):,}  columns: {list(df.columns)}")
    print(f"fraud rows: {int(y.sum()):,} ({y.mean():.4%})")
    print("missing values per column (non-zero only):",
          {c: int(n) for c, n in df.isna().sum().items() if n} or "none")
    if a.time_col:
        t = df[a.time_col]
        print(f"time column '{a.time_col}': min {t.min()}, max {t.max()}, sorted: {bool(t.is_monotonic_increasing)}, "
              f"distinct values: {t.nunique():,}")
        per = df.groupby(a.time_col)[a.label_col].agg(["size", "sum"])
        print(f"rows per time step: median {per['size'].median():.0f}, min {per['size'].min()}, max {per['size'].max()}; "
              f"time steps with fraud: {(per['sum'] > 0).sum():,} of {len(per):,}")
    if a.type_col:
        print("fraud by type:\n", df.groupby(a.type_col)[a.label_col].agg(["size", "sum"]).to_string())
    for c in a.id_cols:
        counts = df[c].value_counts()
        fraud_ids = df.loc[y == 1, c].nunique()
        print(f"\nID column '{c}': {len(counts):,} distinct values")
        print(f"  rows per ID: median {counts.median():.0f}, mean {counts.mean():.2f}, max {counts.max():,}")
        fr = df.loc[y == 1, c].map(counts)
        for k in sorted({2, 5, 8, 12, a.seq_len}):
            n_ids = int((counts >= k).sum())
            print(f"  IDs with >= {k:>2} rows: {n_ids:,} ({n_ids / len(counts):.2%} of IDs, "
                  f"{counts[counts >= k].sum() / len(df):.2%} of rows); "
                  f"fraud rows covered: {int((fr >= k).sum()):,} of {len(fr):,} ({(fr >= k).mean():.1%}); "
                  f"possible stride-1 windows: {int((counts[counts >= k] - k + 1).sum()):,}")
        print(f"  distinct IDs among fraud rows: {fraud_ids:,}")


if __name__ == "__main__":
    main()
