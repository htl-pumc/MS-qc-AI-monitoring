# Ablation and baseline comparisons

## Files

| File | Purpose |
|---|---|
| `run.py` | Run matched per-instrument five-fold comparisons: dual/raw-only/clean-only VAE–MLP, direct MLP, default and internally tuned logistic regression/random forest, and raw missingness rate. Export S11 tables and generate the figure. |
| `plot.py` | Redraw Supplementary Figure 11 and its caption from `Supplementary_Table_S11_folds.csv`. |
| `evaluate.py` | Use retained scores to compute training-threshold classification diagnostics and exploratory paired AUC comparisons. |

## LOIO overview

LOIO is implemented separately in [`../loio/`](../loio/). Each rotation holds out one DDA instrument (120 runs) and uses the other five (600 runs) to fit the peptide panel, reference limits and VAE–MLP. Each run is log-transformed and median-centered over source-defined anchors, then encoded as cleaned and raw missingness. The VAE learns from source-good runs; the MLP learns good/bad classification and outputs logits. Score scaling and the fixed classification threshold use source data only, with the threshold learned through source-instrument leave-one-out validation. The frozen pipeline is tested on the held-out instrument using seeds 42, 100 and 2026, repeating for all six instruments.

The scripts in this directory instead compare methods within each instrument; M3 is an independently modeled DIA cohort.

## Rerun commands

Run the commands below from `ablation_and_baseline/`. The comparisons read
`../data/processed/<instrument>/missingness_features.csv.gz` when present, or
fall back to `missingness_features.csv`, together with `sample_labels.csv`.
Settings come from `../config/reported_cv.csv`.

```bash
# Full comparison; retain the score cache outside the repository.
python -B run.py \
  --data-dir ../data/processed \
  --work-dir /tmp/msqc_ablation_cache \
  --output-dir ../results/figures/revision

# Optional supplementary evaluation from the same score cache.
python -B evaluate.py \
  --work-dir /tmp/msqc_ablation_cache \
  --results-dir ../results/figures/revision

# Redraw S11 from the generated fold-level CSV.
python -B plot.py --results-dir ../results/figures/revision

# Separately rerun LOIO from the original DDA abundance tables.
python -B ../loio/scripts/reproduce.py all \
  --raw-dir ../data/raw/dda \
  --work-dir ../loio/data/reproduction \
  --device cuda
```

Comparison outputs go to `../results/figures/revision/`; new LOIO models, calibrations and results go to `../loio/data/reproduction/`.
