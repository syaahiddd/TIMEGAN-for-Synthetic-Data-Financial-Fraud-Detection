# TimeGAN for Privacy-Preserving Synthetic Financial Data

Final Year Project, Universiti Teknologi PETRONAS (Computer Science).
**Time-Series Generative Adversarial Networks (TimeGAN) for Privacy-Preserving Synthetic Data
Generation in Financial Anomaly and Fraud Detection.**

Fraud is extremely rare and banks cannot share transaction histories. This project trains a
class-conditional TimeGAN on windows of consecutive transactions, generates synthetic
windows (with an explicit fraud share), and tests whether a fraud detector trained **only on
synthetic data** works on real data (TSTR) compared with one trained on real data (TRTR).

## Objectives and how the code answers them

| Objective | Where |
|---|---|
| 1. TimeGAN with embedder, recovery, generator, supervisor, discriminator | `src/timegan.py` |
| 2. Fidelity (PCA, t-SNE, KS, ACF, correlation, discriminative score) and privacy (DCR) | `src/metrics.py` |
| 3. Utility: TSTR vs TRTR (XGBoost; precision, recall, F1, ROC-AUC, PR-AUC), 5% parity check, baselines | `src/downstream.py` |

## Evaluation protocol (identical for every dataset)

* **Chronological split with a gap**: `[train | gap | validation | gap | test]`; the gap rows are
  discarded. Windows are built inside each split, so none spans two splits.
* **Account-level windows** (`group_col` in the config, used for PaySim by destination account): a
  window is an account's last `seq_len` transactions, its label is the label of the last one, and it
  belongs to the split holding that last transaction. Earlier rows are history (as in production), so
  a window's label never depends on past fraud rows. Needs `label_mode: last`.
* **The scaler is fitted on training rows only**; validation/test values are clipped to its range.
* **Class-conditional generation**: a fraud flag for every row of the window (`--cond step`, the
  default) or one label per window (`--cond window`) is fed to the embedder, generator and
  discriminator; a window is "fraud" when any row is, usually 1 row in 24, so per-row flags carry
  far more signal. Fraud windows are oversampled per batch (`--fraud-oversample`). The synthetic
  set has an explicit class mix (`--fraud-share`), so synthetic labels are correct by construction.
  `class_separability` in `metrics.json` checks that synthetic fraud and normal windows differ.
* **Same classifier, hyper-parameters and class-weighting for every scenario**; the decision
  threshold is chosen on the real *validation* split, never on the test set.
* **Parity** is two-sided: a scenario more than 5% above TRTR (e.g. a degenerate threshold that
  flags everything) is not "within the target".
* **Scenarios**: TRTR (real), TSTR (synthetic), TSRTR (real + synthetic fraud), SMOTE (real).
  Mean and std over seeds, moving-block bootstrap 95% interval, and a gap-to-TRTR table with the
  5% target. PR-AUC is the primary metric for rare-event data.
* **Privacy**: membership-inference AUC (0.5 = attacker learns nothing) is reported next to DCR.
* **DCR** uses the full training set and is compared with a real-holdout baseline. It is empirical
  evidence against memorisation, not a privacy guarantee.

## Layout

```
configs/            one YAML per dataset (creditcard, paysim, paysim_by_destination)
src/config.py       validated dataset config
src/data_loader.py  feature preparation, leakage-safe split_and_window
src/timegan.py      conditional TimeGAN (training, sampling, save/load)
src/metrics.py      fidelity and privacy metrics
src/downstream.py   TRTR / TSTR benchmark and parity table
scripts/run_experiment.py   whole pipeline for one config and one GAN seed
scripts/run_all.py          final unattended run: datasets x GAN seeds, resumable, writes FINAL_SUMMARY.md
src/reporting.py            mean ± std over independent GAN trainings
notebooks/03_final_run_colab.ipynb        4-cell Colab driver for the final run
notebooks/02_run_experiment_colab.ipynb   step-by-step driver (smoke runs, single experiments)
tests/              pytest suite
```

`notebooks/01_timegan_training_colab.ipynb` is the earlier exploratory notebook. It predates the
fixes above (its numbers come from the old pipeline), so do not cite its results.

## Quick start

```bash
pip install -r requirements.txt
pytest -q                                   # PyTorch smoke tests are skipped without torch
python scripts/run_experiment.py --config configs/creditcard.yaml --smoke   # tiny end-to-end run
python scripts/run_experiment.py --config configs/creditcard.yaml           # full run (use a GPU)
```

Credit Card Fraud (`creditcard.csv`) goes in `data/raw/`. Results are written to
`results/<dataset>/` (`benchmark.csv`, `parity.csv`, `metrics.json`, `figures/`, `checkpoints/`).
On Google Colab, open `notebooks/02_run_experiment_colab.ipynb` and run all cells.

## Adding a dataset

Copy a file in `configs/`, set the path, label column, time column, columns to drop, columns to
`log1p` and categorical columns to one-hot encode, then run the same script. No code changes.

## Known limitations (state these in the report)

* Credit Card Fraud has no customer IDs: a window is 24 consecutive transactions from different
  cardholders (market-level ordering, not per-customer behaviour).
* Only ~492 fraud transactions exist; with stride-1 windows they appear in many overlapping
  windows, so report the number of independent fraud events next to window counts.
* PaySim is simulated data. `paysim_by_destination.yaml` windows per receiving account (seq_len 8);
  about 65% of fraud rows lie in accounts with too little history and never form a window.
* Class-conditional generation must be validated (fraud-conditioned samples should be closer to real
  fraud than to real normal data); the per-class fidelity metrics and PCA/t-SNE plots are for this.

## Post-hoc variants (no retraining)

`scripts/run_variants.py` reuses the trained generators of a finished run set (read only), applies
post-processing variants to the synthetic set (`src/postprocess.py`: exact 0/1 one-hot columns,
Gaussian noise scaled by the real feature std, cluster-balanced thinning of fraud windows) and
re-runs TSTR / TSRTR. The variant is chosen on the real validation windows, never on the test split,
and every variant is reported. Results go to a separate `--out-root`. Colab driver:
`notebooks/04_posthoc_variants_colab.ipynb`.
