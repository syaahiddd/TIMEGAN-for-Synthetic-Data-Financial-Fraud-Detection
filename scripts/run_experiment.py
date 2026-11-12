"""
End-to-end experiment for one dataset config: split -> train conditional TimeGAN ->
generate -> fidelity / privacy metrics -> TRTR / TSTR benchmark.

    python scripts/run_experiment.py --config configs/creditcard.yaml
    python scripts/run_experiment.py --config configs/creditcard.yaml --smoke      # ~minutes on CPU

Outputs go to results/<dataset name>/ (override with --out): history.csv, metrics.json,
benchmark.csv, parity.csv, figures/*.png, checkpoints/timegan.pt.
The same script and protocol are used for every dataset; only the config differs.
"""

import argparse
import dataclasses
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data_loader import load_dataset  # noqa: E402
from src.downstream import DownstreamBenchmark, make_validation_selector, parity_table, summary_table  # noqa: E402
from src.metrics import (  # noqa: E402
    acf_distance,
    class_separability,
    compute_dcr_metrics,
    compute_discriminative_score,
    cross_correlation_distance,
    evaluate_distribution_overlap,
    ks_feature_scores,
    membership_inference_auc,
)
from src.timegan import TimeGAN, get_device, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="dataset config YAML, e.g. configs/creditcard.yaml")
    p.add_argument("--out", default=None, help="output directory (default results/<name>)")
    p.add_argument("--data-root", default=ROOT, help="folder the config's 'path' is relative to")
    p.add_argument("--hidden-dim", type=int, default=None, help="default: 4 x number of features")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--pretrain-epochs", type=int, default=200,
                   help="maximum length of phases 1 and 2 (they stop earlier on a plateau)")
    p.add_argument("--pretrain-patience", type=int, default=10,
                   help="stop phases 1/2 when the loss improved < --pretrain-tol over this many epochs (0 = off)")
    p.add_argument("--pretrain-tol", type=float, default=0.01)
    p.add_argument("--joint-epochs", type=int, default=200)
    p.add_argument("--cond", choices=("step", "window"), default="step",
                   help="step: condition on per-row fraud flags (recommended); window: one label per window")
    p.add_argument("--fraud-oversample", type=float, default=0.25,
                   help="share of fraud windows per GAN batch (0 = natural class mix)")
    p.add_argument("--max-train-windows", type=int, default=None,
                   help="subsample the GAN training windows (speed); ALL fraud windows are kept and "
                        "only normal windows are subsampled")
    p.add_argument("--n-synth", type=int, default=100000, help="synthetic windows to generate")
    p.add_argument("--fraud-share", type=float, default=0.5, help="fraud share of the synthetic set")
    p.add_argument("--seeds", type=int, default=5, help="classifier seeds for the benchmark")
    p.add_argument("--seed", type=int, default=42, help="seed for the TimeGAN and sampling")
    p.add_argument("--no-disc-score", action="store_true", help="skip the post-hoc discriminative score")
    p.add_argument("--select-every", type=int, default=10,
                   help="every N joint epochs score the generator (classifier trained on synthetic data, "
                        "PR-AUC on the real VALIDATION windows) and keep the best checkpoint; 0 = off")
    p.add_argument("--select-n", type=int, default=10000, help="synthetic windows used per selection check")
    p.add_argument("--no-resume", action="store_true",
                   help="retrain even if checkpoints/timegan.pt already exists in --out")
    p.add_argument("--smoke", action="store_true", help="tiny CPU run to check the pipeline end to end")
    p.add_argument("--load-checkpoint", default=None, help="skip training, load this TimeGAN checkpoint")
    p.add_argument("--save-synthetic", action="store_true", help="also save the synthetic set (.npz)")
    return p.parse_args()


def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def plot_history(history, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    ax[0].plot(history["e_loss"]); ax[0].set_title("Phase 1: reconstruction loss")
    ax[1].plot(history["s_loss"]); ax[1].set_title("Phase 2: supervised loss")
    for key, label in (("g_loss", "total"), ("g_loss_u", "adversarial"),
                       ("g_loss_s", "supervised x100"), ("g_loss_v", "moments x100")):
        ax[2].plot(history[key], label=label)
    ax[2].set_title("Phase 3: generator loss"); ax[2].legend()
    ax[3].plot(history["d_loss"], label="D loss")
    ax[3].plot(history["d_real_prob"], label="D(real)")
    ax[3].plot(history["d_fake_prob"], label="D(fake)")
    ax[3].axhline(1.0 * 2.0794, color="gray", ls=":", label="chance loss (gamma=1)")
    ax[3].set_title("Phase 3: discriminator"); ax[3].legend()
    for a in ax:
        a.set_xlabel("epoch"); a.grid(True, ls="--", alpha=0.4)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def class_fidelity(real_x, synth_x, label, seq_len, device, run_disc):
    out = {
        "ks": {k: v for k, v in ks_feature_scores(real_x, synth_x).items() if k != "per_feature"},
        "acf_distance": acf_distance(real_x, synth_x),
        "cross_corr_distance": cross_correlation_distance(real_x, synth_x),
    }
    if run_disc:
        stride = seq_len if label == "normal" else 1   # fraud windows are not contiguous
        out["discriminative_score"] = compute_discriminative_score(
            real_x, synth_x, device=device, seeds=(0, 1, 2), real_stride=stride)
    return out


def main():
    args = parse_args()
    cfg = load_config(args.config if os.path.isabs(args.config) else os.path.join(os.getcwd(), args.config))
    if args.smoke:
        if not cfg.group_col:       # with account groups a short slice has no long sequences: keep all rows
            cfg = dataclasses.replace(cfg, max_rows=min(cfg.max_rows or 30000, 30000))
        args.pretrain_epochs, args.joint_epochs = 1, 2
        args.max_train_windows, args.n_synth, args.seeds = 3000, 1000, 2
        args.hidden_dim = args.hidden_dim or 16
        args.no_disc_score = True
    out = args.out or os.path.join(ROOT, "results", cfg.name + ("_smoke" if args.smoke else ""))
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)

    set_seed(args.seed)
    device = get_device()
    print(f"Dataset: {cfg.name} | device: {device} | output: {out}")

    # ---------------- data ----------------
    t0 = time.time()
    splits = load_dataset(cfg, data_root=args.data_root)
    print(splits.summary())
    splits.save_scaler(os.path.join(out, "checkpoints", "scaler.joblib"))
    x_train, y_train, s_train = splits.x_train, splits.y_train, splits.s_train
    if args.max_train_windows and len(x_train) > args.max_train_windows:
        rng = np.random.default_rng(args.seed)
        fraud_idx = np.flatnonzero(y_train == 1)
        normal_idx = np.flatnonzero(y_train == 0)
        n_normal = max(args.max_train_windows - len(fraud_idx), args.max_train_windows // 2)
        idx = np.sort(np.concatenate([fraud_idx, rng.choice(normal_idx, min(n_normal, len(normal_idx)), replace=False)]))
        x_train, y_train, s_train = x_train[idx], y_train[idx], s_train[idx]
        print(f"GAN training on {len(x_train)} windows ({len(fraud_idx)} fraud windows kept, normal subsampled)")
    n_feat = x_train.shape[2]
    report = {"config": dataclasses.asdict(cfg), "args": vars(args), "split_meta": splits.meta,
              "n_features": n_feat, "feature_names": splits.feature_names}

    # ---------------- model ----------------
    ckpt_path = os.path.join(out, "checkpoints", "timegan.pt")
    sel_path = os.path.join(out, "checkpoints", "selection.json")
    resume = (not args.load_checkpoint and not args.no_resume and not args.smoke
              and os.path.exists(ckpt_path))
    if args.load_checkpoint or resume:
        src = args.load_checkpoint or ckpt_path
        model = TimeGAN.load(src, device=device)
        print(f"{'Resuming from' if resume else 'Loaded'} checkpoint {src} (training skipped)")
        if resume and os.path.exists(sel_path):
            report["checkpoint_selection"] = json.load(open(sel_path))
    else:
        model = TimeGAN(
            feature_dim=n_feat, seq_len=cfg.seq_len, hidden_dim=args.hidden_dim or 4 * n_feat,
            cond_dim=1, step_cond=args.cond == "step", seed=args.seed, device=device,
        )
        select_fn = None
        if args.select_every > 0:
            if len(np.unique(splits.y_val)) < 2:
                print("WARNING: validation windows have one class only; checkpoint selection is off")
            else:
                select_fn = make_validation_selector(
                    splits.x_val, splits.y_val, n_synth=args.select_n, fraud_share=args.fraud_share,
                    fraud_masks=s_train[y_train == 1] if args.cond == "step" else None, seed=args.seed,
                )
        history = model.fit(
            x_train, s_train if args.cond == "step" else y_train, batch_size=args.batch_size,
            pretrain_epochs=args.pretrain_epochs, joint_epochs=args.joint_epochs,
            fraud_oversample=args.fraud_oversample or None,
            pretrain_patience=args.pretrain_patience, pretrain_tol=args.pretrain_tol,
            select_fn=select_fn, select_every=max(args.select_every, 1),
        )
        if history.get("select_score"):
            report["checkpoint_selection"] = {
                "metric": "PR-AUC on real validation windows (classifier trained on synthetic data)",
                "best_epoch": history.get("best_epoch", [None])[0],
                "epochs": history["select_epoch"], "scores": history["select_score"],
            }
        if "checkpoint_selection" in report:
            with open(sel_path, "w") as fh:
                json.dump(jsonable(report["checkpoint_selection"]), fh)
        pd.DataFrame({k: pd.Series(v) for k, v in history.items()}).to_csv(os.path.join(out, "history.csv"), index=False)
        plot_history(history, os.path.join(out, "figures", "training_losses.png"))
        model.save(ckpt_path)
    step_mode = bool(getattr(model, "step_cond", False))
    report["gan_diagnostics"] = model.diagnostics(x_train, s_train if step_mode else y_train)
    print("Diagnostics:", report["gan_diagnostics"])

    # ---------------- generate ----------------
    n_fraud = int(round(args.n_synth * args.fraud_share))
    if step_mode:
        x_syn, y_syn = model.generate_balanced(args.n_synth - n_fraud, n_fraud, seed=args.seed,
                                               fraud_masks=s_train[y_train == 1])
    else:
        x_syn, y_syn = model.generate_balanced(args.n_synth - n_fraud, n_fraud, seed=args.seed)
    if args.save_synthetic:
        np.savez_compressed(os.path.join(out, "synthetic.npz"), x=x_syn, y=y_syn)
    print(f"Synthetic set: {x_syn.shape}, fraud share {y_syn.mean():.2f}")

    # ---------------- are the synthetic classes separable, like the real ones? ----------------
    report["class_separability"] = {
        "real_train_cv_auc": class_separability(splits.x_train, splits.y_train, seed=args.seed),
        "synthetic_cv_auc": class_separability(x_syn, y_syn, seed=args.seed),
    }
    print("Class separability (CV ROC-AUC, fraud vs normal):", report["class_separability"])

    # ---------------- fidelity (per class) ----------------
    real_by = {"normal": x_train[y_train == 0], "fraud": x_train[y_train == 1]}
    syn_by = {"normal": x_syn[y_syn == 0], "fraud": x_syn[y_syn == 1]}
    report["fidelity"] = {}
    for label in ("normal", "fraud"):
        if len(real_by[label]) < 50 or len(syn_by[label]) < 50:
            print(f"fidelity[{label}]: too few windows, skipped")
            continue
        report["fidelity"][label] = class_fidelity(
            real_by[label], syn_by[label], label, cfg.seq_len, device, not args.no_disc_score)
    report["pca_tsne"] = evaluate_distribution_overlap(
        x_train, x_syn, n_samples=1000, real_labels=y_train, synth_labels=y_syn,
        save_path=os.path.join(out, "figures", "pca_tsne.png"), seed=args.seed)

    # ---------------- privacy ----------------
    report["privacy"] = {"all": compute_dcr_metrics(splits.x_train, x_syn, splits.x_test, seed=args.seed)}
    te_fraud = splits.x_test[splits.y_test == 1]
    tr_fraud = splits.x_train[splits.y_train == 1]
    if len(te_fraud) >= 30 and len(syn_by["fraud"]) >= 30:
        report["privacy"]["fraud_only"] = compute_dcr_metrics(tr_fraud, syn_by["fraud"], te_fraud, seed=args.seed)
        report["privacy"]["fraud_only"]["membership_inference"] = membership_inference_auc(
            tr_fraud, te_fraud, syn_by["fraud"], seed=args.seed)
    else:
        print("privacy[fraud_only]: too few real test fraud windows, skipped")
    report["privacy"]["all"]["membership_inference"] = membership_inference_auc(
        splits.x_train, splits.x_test, x_syn, seed=args.seed)
    print("Privacy:", json.dumps(jsonable(report["privacy"]), indent=1))

    # ---------------- downstream benchmark ----------------
    bench = DownstreamBenchmark(seeds=tuple(range(args.seeds)), n_bootstrap=20 if args.smoke else 100)
    results = bench.run(
        real_train=(splits.x_train, splits.y_train), real_val=(splits.x_val, splits.y_val),
        real_test=(splits.x_test, splits.y_test), synth_train=(x_syn, y_syn),
    )
    parity = parity_table(results)
    results.to_csv(os.path.join(out, "benchmark.csv"), index=False)
    parity.to_csv(os.path.join(out, "parity.csv"), index=False)
    print("\n" + summary_table(results).to_string())
    print("\nGap to TRTR (target <= 5%):")
    print(parity.to_string(index=False))

    report["runtime_seconds"] = time.time() - t0
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(jsonable(report), fh, indent=2)
    print(f"\nDone in {report['runtime_seconds'] / 60:.1f} min. Results in {out}")


if __name__ == "__main__":
    main()
