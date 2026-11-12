"""
Run the final experiment set unattended: every dataset x several independent GAN trainings.

    python scripts/run_all.py --out-root /content/drive/MyDrive/TimeGAN_FYP_Outputs/final

* Round-robin order (dataset A seed 0, dataset B seed 0, A seed 1, ...), so if the session dies you
  already hold a complete result for every dataset.
* Resumable: a run with metrics.json is skipped; a run whose GAN finished training reuses its
  checkpoint (only generation and evaluation are redone). Just run the same command again.
* After every finished run the per-dataset summary (mean ± std over GAN trainings) is rewritten.
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.reporting import find_runs, write_dataset_report  # noqa: E402

RECIPE = [   # validated recipe from the Credit Card run (selection peaked before epoch 60)
    "--cond", "step", "--fraud-oversample", "0.25",
    "--pretrain-epochs", "150", "--joint-epochs", "60",
    "--max-train-windows", "60000", "--select-every", "10",
    "--n-synth", "100000", "--fraud-share", "0.5", "--seeds", "5",
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-root", required=True)
    p.add_argument("--datasets", nargs="+", default=["creditcard", "paysim_by_destination"],
                   help="names of files in configs/ (without .yaml)")
    p.add_argument("--gan-seeds", type=int, default=3, help="independent GAN trainings per dataset")
    p.add_argument("--data-root", default=ROOT)
    args = p.parse_args()

    failed = []
    for seed in range(args.gan_seeds):
        for name in args.datasets:
            run = os.path.join(args.out_root, name, f"seed{seed}")
            if os.path.exists(os.path.join(run, "metrics.json")):
                print(f"[skip] {name} seed {seed}: already finished", flush=True)
                continue
            print(f"\n===== {name} | GAN seed {seed} =====", flush=True)
            cmd = [sys.executable, os.path.join(ROOT, "scripts", "run_experiment.py"),
                   "--config", os.path.join(ROOT, "configs", f"{name}.yaml"), "--out", run,
                   "--seed", str(seed), "--data-root", args.data_root] + RECIPE
            if subprocess.call(cmd, cwd=ROOT) != 0:
                print(f"[FAILED] {name} seed {seed}; continuing with the others", flush=True)
                failed.append((name, seed))
                continue
            path = write_dataset_report(os.path.join(args.out_root, name), name)
            print(f"[summary] {path}", flush=True)

    print("\n==================== FINISHED ====================")
    for name in args.datasets:
        d = os.path.join(args.out_root, name)
        path = write_dataset_report(d, name)
        print(f"{name}: {len(find_runs(d))}/{args.gan_seeds} runs finished. Summary: {path or 'none'}")
    if failed:
        print("Failed runs (rerun the same command to retry):", failed)


if __name__ == "__main__":
    main()
