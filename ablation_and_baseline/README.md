# Ablation and baseline comparisons

## Files

| File | Purpose |
|---|---|
| `run.py` | Run the matched five-fold ablation and baseline comparisons, export the result tables, and generate Supplementary Figure 11. |
| `plot.py` | Redraw Supplementary Figure 11 from the generated fold-level table. |
| `evaluate.py` | Compute training-threshold classification diagnostics and exploratory paired AUC comparisons from retained scores. |

## Method overview

The six DDA instruments are modeled separately, and M3 is treated as an independent DIA cohort. All methods use the same fixed features, labels, and matched stratified five-fold splits. The comparison includes dual-channel, raw-only, and clean-only VAE–MLP models; a direct MLP; default and nested three-fold-tuned logistic regression and random forest models; and raw missingness rate. Neural models use CUDA with PyTorch 2.6.0, while logistic regression and random forest run on CPU.

The reported summaries include fold-level and pooled out-of-fold ROC AUC and average precision. The optional evaluation script also calculates classification diagnostics using thresholds selected from training scores and exploratory paired AUC comparisons.

## Rerun commands

Run these commands from `ablation_and_baseline/`. Inputs are read from `../data/processed/<instrument>/`: `missingness_features.csv.gz` is used when present, otherwise `missingness_features.csv`, together with `sample_labels.csv`. Per-instrument settings are read from `../config/reported_cv.csv`.

```bash
# Run the full comparison and retain its score cache outside the repository.
python -B run.py \
  --data-dir ../data/processed \
  --work-dir /tmp/msqc_ablation_cache \
  --output-dir ../results/figures/revision

# Optionally compute supplementary diagnostics from the retained cache.
python -B evaluate.py \
  --work-dir /tmp/msqc_ablation_cache \
  --results-dir ../results/figures/revision

# Redraw Supplementary Figure 11 from the generated fold-level table.
python -B plot.py --results-dir ../results/figures/revision
```
