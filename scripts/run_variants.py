"""
Post-hoc variants of the synthetic set, reusing the TimeGAN checkpoints of a finished run set.
No GAN is retrained: for every dataset and GAN seed the saved generator produces the same synthetic
set as in the main run, then each variant (see src/postprocess.py) is applied and benchmarked.

    python scripts/run_variants.py \
        --src-root /content/drive/MyDrive/TimeGAN_FYP_Outputs/final \
        --out-root /content/drive/MyDrive/TimeGAN_FYP_Outputs/final_v2

* --src-root is only READ (checkpoints/timegan.pt). Results go to --out-root, which must be a
  different folder, so the main results can never be overwritten.
* Resumable: a run that has variants_summary.json is skipped.
* The "selected" variant per run is the one with the best PR-AUC of a synthetic-trained classifier
  on the real VALIDATION windows; the test split plays no part in that choice. All variants are
  reported, so nothing is hidden.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.downstream import (  # noqa: E402
    DownstreamBenchmark,
    class_weights,
    default_classifier_factory,
    extract_features,
)
from src.metrics import class_separability, compute_dcr_metrics, membership_inference_auc  # noqa: E402
from src.postprocess import apply_variant, binary_columns, feature_std, make_variants  # noqa: E402
from src.reporting import write_variants_report  # noqa: E402


def validation_pr_auc(x_syn, y_syn, x_val, y_val, seeds=(0, 1, 2)):
    """PR-AUC on the real validation windows of classifiers trained on one synthetic set."""
    ftr, fva = extract_features(x_syn), extract_features(x_val)
    w = class_weights(y_syn)
    scores = []
    for s in seeds:
        clf = default_classifier_factory(s)
        clf.fit(ftr, y_syn, sample_weight=w)
        scores.append(average_precision_score(y_val, clf.predict_proba(fva)[:, 1]))
    return float(np.mean(scores))


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def run_one(name, seed, splits, args, src_dir, out_dir, device):
    from src.timegan import TimeGAN, set_seed

    set_seed(seed)
    t0 = time.time()
    model = TimeGAN.load(os.path.join(src_dir, "checkpoints", "timegan.pt"), device=device)
    n_fraud = int(round(args.n_synth * args.fraud_share))
    kw = {"fraud_masks": splits.s_train[splits.y_train == 1]} if getattr(model, "step_cond", False) else {}
    x_syn, y_syn = model.generate_balanced(args.n_synth - n_fraud, n_fraud, seed=seed, **kw)
    bcols, std = binary_columns(splits.x_train), feature_std(splits.x_train)
    variants = make_variants(bool(bcols.any()), tuple(args.noise_levels))
    print(f"[{name} seed {seed}] synthetic {x_syn.shape}, binary columns: {int(bcols.sum())}, "
          f"variants: {[v.name for v in variants]}", flush=True)

    bench = DownstreamBenchmark(seeds=tuple(range(args.seeds)), n_bootstrap=args.bootstrap)
    real = dict(real_train=(splits.x_train, splits.y_train), real_val=(splits.x_val, splits.y_val),
                real_test=(splits.x_test, splits.y_test))
    rows, info, sets = [], {}, {}
    for i, v in enumerate(variants):
        x_v, y_v = apply_variant(v, x_syn, y_syn, bcols, std, seed=seed)
        sets[v.name] = (x_v, y_v)
        res = bench.run(**real, synth_train=(x_v, y_v), include_baselines=(i == 0), include_trtr=(i == 0))
        res.insert(0, "variant", np.where(res["scenario"].str.startswith(("TRTR", "SMOTE")), "reference", v.name))
        rows.append(res)
        info[v.name] = {
            "val_pr_auc": validation_pr_auc(x_v, y_v, splits.x_val, splits.y_val),
            "separability_cv_auc": class_separability(x_v, y_v, seed=seed),
            "n_windows": int(len(y_v)), "fraud_share": float(np.mean(y_v)),
        }
        print(f"   {v.name:22s} val PR-AUC {info[v.name]['val_pr_auc']:.3f} | separability "
              f"{info[v.name]['separability_cv_auc']:.3f}", flush=True)
    selected = max(info, key=lambda k: (np.nan_to_num(info[k]["val_pr_auc"], nan=-1), k == "base"))
    privacy = {}
    for nm in dict.fromkeys(["base", selected]):
        xs, _ = sets[nm]
        privacy[nm] = {
            "dcr": compute_dcr_metrics(splits.x_train, xs, splits.x_test, seed=seed),
            "membership_inference": membership_inference_auc(splits.x_train, splits.x_test, xs, seed=seed),
        }
    os.makedirs(out_dir, exist_ok=True)
    full = pd.concat(rows, ignore_index=True)
    full.to_csv(os.path.join(out_dir, "variants_benchmark.csv"), index=False)
    with open(os.path.join(out_dir, "variants_summary.json"), "w") as fh:   # written last = "finished"
        json.dump(jsonable({"variants": info, "selected_by_validation": selected, "privacy": privacy,
                            "args": vars(args), "runtime_seconds": time.time() - t0}), fh, indent=2)
    print(f"[{name} seed {seed}] selected by validation: {selected} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src-root", required=True, help="finished run set (read only)")
    p.add_argument("--out-root", required=True, help="where variant results go (must differ from --src-root)")
    p.add_argument("--datasets", nargs="+", default=["creditcard", "paysim_by_destination"])
    p.add_argument("--gan-seeds", type=int, default=3)
    p.add_argument("--data-root", default=ROOT)
    p.add_argument("--seeds", type=int, default=5, help="classifier seeds")
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--n-synth", type=int, default=100000)
    p.add_argument("--fraud-share", type=float, default=0.5)
    p.add_argument("--noise-levels", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    args = p.parse_args()
    if os.path.realpath(args.src_root) == os.path.realpath(args.out_root):
        sys.exit("--out-root must differ from --src-root (the main results are never overwritten)")

    from src.timegan import get_device
    device = get_device()
    for name in args.datasets:
        todo = [s for s in range(args.gan_seeds)
                if not os.path.exists(os.path.join(args.out_root, name, f"seed{s}", "variants_summary.json"))]
        if not todo:
            print(f"[skip] {name}: all runs already done", flush=True)
        else:
            cfg = load_config(os.path.join(ROOT, "configs", f"{name}.yaml"))
            splits = load_dataset(cfg, data_root=args.data_root)      # loaded once per dataset
            print(splits.summary(), flush=True)
            for s in todo:
                src = os.path.join(args.src_root, name, f"seed{s}")
                if not os.path.exists(os.path.join(src, "checkpoints", "timegan.pt")):
                    print(f"[missing] no checkpoint in {src}; skipped", flush=True)
                    continue
                run_one(name, s, splits, args, src, os.path.join(args.out_root, name, f"seed{s}"), device)
        path = write_variants_report(os.path.join(args.out_root, name), name)
        print(f"[summary] {path or 'none yet'}", flush=True)


if __name__ == "__main__":
    main()
