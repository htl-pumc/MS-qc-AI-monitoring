# Leave-one-instrument-out validation

## Files

| File or directory | Purpose |
|---|---|
| `scripts/reproduce.py` | Run preprocessing, training, source-only calibration, and evaluation. |
| `scripts/prepare_centered.R` | Fit source-derived peptide references and construct centered missingness features. |
| `scripts/apply_reference.R` | Apply a frozen reference to query abundance tables. |
| `scripts/base_model.py`, `scripts/model.py` | Define the VAE–MLP architecture and train the logit-output classifier. |
| `scripts/thresholds.py` | Fit the fixed source-only threshold and classify scores. |
| `scripts/predict.py` | Apply a saved model, reference, and calibration to raw peptide abundances. |
| `scripts/evaluate.py` | Recompute metrics from saved LOIO predictions. |
| `scripts/plot_supplementary_fig9_bc.py` | Draw the ROC and AUC panels of Supplementary Figure 9. |
| `data/sample_labels.csv`, `data/source_validation_predictions.csv` | Sample labels and retained source-instrument validation predictions. |
| `data/references/`, `data/calibration/` | Frozen preprocessing references and target/seed-specific calibration parameters. |
| `data/results/` | Retained predictions, thresholds, and reported metrics. |
| `models/inner/`, `models/outer/` | Source-validation and final LOIO checkpoints, distributed through the Zenodo archive linked in the [repository README](../README.md). |

## Method overview

Each rotation holds out one of the six DDA instruments (120 runs) and uses the
other five instruments (600 runs) as sources. Peptide abundances are transformed
with `log2(x + 1)` and median-centered per run over source-defined anchors.
The peptide panel and outlier limits are fitted on source data, then used to
encode cleaned and raw missingness. The VAE learns from source-good runs; the
MLP learns good/bad classification and outputs logits.

Score scaling uses source scores, and the fixed decision threshold is fitted
through leave-one-source-instrument-out validation within the five sources.
The frozen pipeline is evaluated on the held-out instrument using seeds 42,
100, and 2026, repeating across all six targets. Target labels are used only
for evaluation after predictions have been fixed.

## Rerun commands

Run the commands below from `loio/`, using the environment described in the
[repository README](../README.md). Full reproduction requires `Rscript` and
reads `../data/raw/dda/<instrument>_peptide_auc.csv` and
`<instrument>_good_samples.csv`. The training command below uses CUDA.

```bash
# Reproduce preprocessing, inner/outer models, calibration, and metrics.
python -B scripts/reproduce.py all \
  --raw-dir ../data/raw/dda \
  --work-dir data/reproduction \
  --device cuda

# Recompute metrics from the retained predictions without retraining.
python -B scripts/evaluate.py \
  --predictions data/results/predictions.csv \
  --output-dir data/reproduced_metrics

# Redraw the B/C panels from the retained predictions.
python -B scripts/plot_supplementary_fig9_bc.py

# Apply an archived checkpoint after extracting the LOIO archive.
python -B scripts/predict.py \
  --model models/outer/fusion2/seed100/model.pt \
  --reference data/references/outer/fusion2/reference.rds \
  --calibration data/calibration/fusion2_seed100.json \
  --input ../data/raw/dda/fusion2_peptide_auc.csv \
  --output data/reproduction/fusion2_predictions.csv \
  --device cpu
```

Full reproduction writes to `data/reproduction/`; metric recomputation writes
to `data/reproduced_metrics/`. The plotting script writes
`Supplementary_Figure_9_BC.pdf` and `.png` to `../results/figures/revision/`.
Use new work/output paths when repeating commands that refuse existing outputs.
