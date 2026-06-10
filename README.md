# Parkinson's Disease Gene Expression & ML Classification

A reproducible Snakemake pipeline for multi-cohort microarray analysis and machine learning classification of Parkinson's disease using publicly available GEO datasets.

## Overview

This pipeline processes three independent blood microarray cohorts from GEO, identifies differentially expressed genes (DEGs), corrects for cross-dataset batch effects, and trains SVM and MLP classifiers for PD vs. control classification.

| Dataset  | Platform | Samples | PD | Control |
|----------|----------|---------|-----|---------|
| GSE6613  | GPL96    | 105     | 50  | 55      |
| GSE7621  | GPL570   | 25      | 16  | 9       |
| GSE20141 | GPL570   | 18      | 10  | 8       |

## Pipeline Steps

```
download → preprocess → deg_analysis → classify → visualize
```

1. **download** — fetches each GEO dataset via GEOparse, extracts expression matrix and sample labels
2. **preprocess** — maps Affymetrix probe IDs to gene symbols (GPL annotation), collapses duplicates by mean, applies quantile normalization
3. **deg_analysis** — Welch's t-test DEG analysis per dataset, identifies genes significant in ≥2/3 cohorts
4. **classify** — combines datasets, applies per-cohort mean-centering to correct batch effects, trains SVM and MLP with stratified 5-fold CV
5. **visualize** — volcano plots, PCA batch diagnosis, t-SNE, ROC curve, SVM feature weights

## Results

| Model        | Accuracy       | F1    | ROC-AUC |
|--------------|----------------|-------|---------|
| SVM (linear) | 0.709 ± 0.103  | 0.716 | 0.776   |
| MLP (64-32)  | 0.723 ± 0.055  | 0.740 | 0.777   |

*Evaluated on batch-corrected data, stratified 5-fold CV, 148 samples × 2,188 DEG features.*

**Note on accuracy:** An earlier MATLAB implementation of this project reported ~93% accuracy. That figure reflects data leakage — the full dataset was scaled before train/test splitting. The numbers above use proper pipelines where scaling is fit only on training folds.

Key findings:
- PCA reveals strong batch effects across cohorts (PC1 explains 62.5% of variance, driven by dataset identity rather than disease status)
- After mean-centering correction, MLP outperforms SVM (0.777 vs 0.776 AUC)
- NUPR1 and BECN1 identified as consistently dysregulated across ≥2 cohorts — both have established roles in neurodegeneration and autophagy

## Setup

```bash
# Create environment
conda env create -f workflow/envs/pd_rnaseq.yaml
conda activate pd-rnaseq

# Run full pipeline
snakemake --cores 4

# Dry run (shows DAG without executing)
snakemake --dry-run

# Visualize DAG
snakemake --dag | dot -Tpng > dag.png
```

## Requirements

- Python 3.12
- Snakemake
- GEOparse, numpy, pandas, scipy, scikit-learn, matplotlib, statsmodels

See `workflow/envs/pd_rnaseq.yaml` for full pinned environment.

## Project Structure

```
pd-rnaseq-pipeline/
├── Snakefile                        # pipeline definition
├── config/config.yaml               # all parameters (thresholds, accessions, ML settings)
├── workflow/
│   ├── rules/                       # one .smk file per pipeline stage
│   ├── scripts/                     # one .py script per rule
│   └── envs/pd_rnaseq.yaml          # conda environment
├── data/raw/                        # GEO cache (gitignored)
├── results/                         # intermediate + final outputs (gitignored)
└── figures/                         # generated plots (gitignored)
```
