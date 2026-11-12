"""Combine several GAN-seed runs of one dataset into one summary (mean/std over GAN trainings)."""

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from .downstream import METRICS, parity_table


def find_runs(dataset_dir: str) -> List[str]:
    """Run folders (seed0, seed1, ...) of one dataset that finished (have metrics.json)."""
    if not os.path.isdir(dataset_dir):
        return []
    runs = [os.path.join(dataset_dir, d) for d in sorted(os.listdir(dataset_dir))]
    return [r for r in runs if os.path.exists(os.path.join(r, "metrics.json"))
            and os.path.exists(os.path.join(r, "benchmark.csv"))]


def aggregate_benchmark(run_dirs: List[str]) -> pd.DataFrame:
    """
    One row per (scenario, metric): ``mean`` is the average of the per-run means and ``std`` is the
    spread BETWEEN independent GAN trainings (ddof=1; 0 for a single run), so the error bar includes
    GAN variance, not only classifier-seed variance. ``n_runs`` says how many trainings.
    """
    frames = []
    for i, r in enumerate(run_dirs):
        df = pd.read_csv(os.path.join(r, "benchmark.csv"))[["scenario", "metric", "mean"]]
        frames.append(df.assign(run=i))
    allr = pd.concat(frames, ignore_index=True)
    g = allr.groupby(["scenario", "metric"], sort=False)["mean"]
    out = pd.DataFrame({
        "mean": g.mean(),
        "std": g.std(ddof=1).fillna(0.0) if len(run_dirs) > 1 else 0.0,
        "min": g.min(), "max": g.max(), "n_runs": g.count(),
    }).reset_index()
    order = {m: i for i, m in enumerate(METRICS)}
    out["_o"] = out["metric"].map(order)
    return out.sort_values(["scenario", "_o"], kind="stable").drop(columns="_o").reset_index(drop=True)


def _flat(d, prefix=""):
    items = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            items.update(_flat(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            items[key] = float(v)
    return items


def aggregate_diagnostics(run_dirs: List[str]) -> pd.DataFrame:
    """Mean/std over runs of every numeric fidelity / privacy / separability number."""
    rows = []
    for r in run_dirs:
        rep = json.load(open(os.path.join(r, "metrics.json")))
        flat = {}
        for part in ("fidelity", "privacy", "class_separability"):
            if part in rep:
                flat.update(_flat(rep[part], part + "."))
        rows.append(flat)
    df = pd.DataFrame(rows)
    scalars = [c for c in df.columns if not c.endswith(("scores",))]
    return pd.DataFrame({"mean": df[scalars].mean(), "std": df[scalars].std(ddof=1) if len(df) > 1 else 0.0,
                         "n_runs": df[scalars].count()}).rename_axis("quantity").reset_index()


def write_dataset_report(dataset_dir: str, name: str) -> str:
    """Write summary CSVs and a plain-language markdown summary; returns the markdown path."""
    runs = find_runs(dataset_dir)
    if not runs:
        return ""
    bench = aggregate_benchmark(runs)
    parity = parity_table(bench)
    diag = aggregate_diagnostics(runs)
    bench.to_csv(os.path.join(dataset_dir, "final_benchmark.csv"), index=False)
    parity.to_csv(os.path.join(dataset_dir, "final_parity.csv"), index=False)
    diag.to_csv(os.path.join(dataset_dir, "final_diagnostics.csv"), index=False)

    cell = bench.assign(t=bench.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1))
    table = cell.pivot(index="metric", columns="scenario", values="t").reindex(list(METRICS))
    table = table[list(dict.fromkeys(bench["scenario"]))]
    tstr = parity[parity["scenario"].str.startswith("TSTR")]
    met = tstr[tstr["within_target"]]["metric"].tolist()
    lines = [
        f"# {name}: summary over {len(runs)} independent GAN training(s)", "",
        "Cells are mean ± std between GAN trainings (each training itself averages several classifier seeds).", "",
        "```", table.to_string(), "```", "",
        "## Gap to real-data baseline (TRTR), target |gap| <= 5%", "",
        "```", parity.assign(relative_gap=parity["relative_gap"].round(3)).to_string(index=False), "```", "",
        f"TSTR is within 5% of TRTR on: {', '.join(met) if met else 'none of the five metrics'}.", "",
    ]
    if len(runs) < 3:
        lines += [f"Only {len(runs)} GAN training(s) finished: treat the spread as indicative only.", ""]
    path = os.path.join(dataset_dir, "FINAL_SUMMARY.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    return path


# ---------------------------------------------------------------------------------------------
# Post-hoc variants (scripts/run_variants.py)
# ---------------------------------------------------------------------------------------------

def find_variant_runs(dataset_dir: str) -> List[str]:
    if not os.path.isdir(dataset_dir):
        return []
    runs = [os.path.join(dataset_dir, d) for d in sorted(os.listdir(dataset_dir))]
    return [r for r in runs if os.path.exists(os.path.join(r, "variants_summary.json"))
            and os.path.exists(os.path.join(r, "variants_benchmark.csv"))]


def _variant_frames(run_dirs: List[str]) -> pd.DataFrame:
    """Long table (run, scenario label, metric, mean): TRTR/SMOTE once, every variant's TSTR/TSRTR,
    and the validation-selected variant's rows under the label 'selected | ...'."""
    frames = []
    for i, r in enumerate(run_dirs):
        df = pd.read_csv(os.path.join(r, "variants_benchmark.csv"))
        sel = json.load(open(os.path.join(r, "variants_summary.json")))["selected_by_validation"]
        lab = df.assign(scenario=np.where(
            df["variant"] == "reference", df["scenario"], df["variant"] + " | " + df["scenario"]))
        chosen = df[df["variant"] == sel].assign(scenario=lambda d: "selected | " + d["scenario"])
        frames.append(pd.concat([lab, chosen], ignore_index=True)[["scenario", "metric", "mean"]].assign(run=i))
    return pd.concat(frames, ignore_index=True)


def aggregate_variants(run_dirs: List[str]) -> pd.DataFrame:
    allr = _variant_frames(run_dirs)
    g = allr.groupby(["scenario", "metric"], sort=False)["mean"]
    out = pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=1).fillna(0.0) if len(run_dirs) > 1 else 0.0,
                        "n_runs": g.count()}).reset_index()
    return out


def write_variants_report(dataset_dir: str, name: str) -> str:
    runs = find_variant_runs(dataset_dir)
    if not runs:
        return ""
    agg = aggregate_variants(runs)
    parity = parity_table(agg)
    agg.to_csv(os.path.join(dataset_dir, "variants_benchmark_agg.csv"), index=False)
    parity.to_csv(os.path.join(dataset_dir, "variants_parity.csv"), index=False)

    infos = [json.load(open(os.path.join(r, "variants_summary.json"))) for r in runs]
    names = list(infos[0]["variants"])
    diag = pd.DataFrame({
        "val_pr_auc": [np.mean([i["variants"][n]["val_pr_auc"] for i in infos]) for n in names],
        "separability": [np.mean([i["variants"][n]["separability_cv_auc"] for i in infos]) for n in names],
        "times_selected": [sum(i["selected_by_validation"] == n for i in infos) for n in names],
    }, index=names)
    a = agg.set_index(["scenario", "metric"])["mean"]
    s = agg.set_index(["scenario", "metric"])["std"]

    def cell(scen, m):
        return f"{a[(scen, m)]:.3f} ± {s[(scen, m)]:.3f}" if (scen, m) in a.index else "n/a"

    rows = []
    for n in names:
        for sc in ("TSTR (synthetic)", "TSRTR (real + synthetic fraud)"):
            rows.append({"variant": n, "scenario": sc, **{m: cell(f"{n} | {sc}", m) for m in METRICS}})
    for sc in ("TSTR (synthetic)", "TSRTR (real + synthetic fraud)"):
        rows.append({"variant": "SELECTED on validation", "scenario": sc,
                     **{m: cell(f"selected | {sc}", m) for m in METRICS}})
    rows += [{"variant": "reference", "scenario": sc, **{m: cell(sc, m) for m in METRICS}}
             for sc in ("TRTR (real)", "SMOTE (real)")]
    table = pd.DataFrame(rows)

    sel_par = parity[parity["scenario"] == "selected | TSTR (synthetic)"]
    met = sel_par[sel_par["within_target"]]["metric"].tolist()
    lines = [
        f"# {name}: post-hoc variants over {len(runs)} GAN training(s) (same generators as the main run)", "",
        "Cells are mean ± std between GAN trainings. 'SELECTED' = per run, the variant with the best "
        "synthetic-trained PR-AUC on the real VALIDATION windows (the test split plays no part in the choice).", "",
        "## Test-set results", "", "```", table.to_string(index=False), "```", "",
        "## Validation score and class separability per variant (mean over runs)", "",
        "Real-data class separability is in final_diagnostics.csv; closer synthetic values are better.", "",
        "```", diag.round(3).to_string(), "```", "",
        f"Selected-variant TSTR is within 5% of TRTR on: {', '.join(met) if met else 'none of the five metrics'}.", "",
    ]
    if len(runs) < 3:
        lines += [f"Only {len(runs)} run(s) finished: indicative only.", ""]
    path = os.path.join(dataset_dir, "VARIANTS_SUMMARY.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    return path
