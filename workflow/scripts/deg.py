"""
deg.py
------
Runs Welch's t-test DEG analysis on each dataset, then finds genes
significant in at least 2/3 datasets (direction-consistent, no sex/unannotated genes).

Snakemake inputs/outputs:
  snakemake.input.counts  — list of normalized count parquets [GSE6613, GSE7621, GSE20141]
  snakemake.input.labels  — list of label CSVs
  snakemake.params.*      — thresholds and gene filters from config
  snakemake.output.degs   — list of per-dataset DEG CSVs
  snakemake.output.shared — shared signature CSV
"""

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from pathlib import Path


def run_deg_analysis(
    counts: pd.DataFrame,
    labels: pd.Series,
    pval_thresh: float,
    log2fc_thresh: float,
) -> pd.DataFrame:
    labels = labels[counts.columns]
    pd_samples   = counts.columns[labels == 1]
    ctrl_samples = counts.columns[labels == 0]

    log2_counts = np.log2(counts + 1.0)
    pd_expr     = log2_counts[pd_samples].values
    ctrl_expr   = log2_counts[ctrl_samples].values

    _, pvals = ttest_ind(pd_expr, ctrl_expr, axis=1, equal_var=False)

    log2fc = pd_expr.mean(axis=1) - ctrl_expr.mean(axis=1)

    results = pd.DataFrame(
        {"log2fc": log2fc, "pval": pvals},
        index=counts.index
    )
    results["significant"] = (
        (results["pval"] < pval_thresh) &
        (results["log2fc"].abs() >= log2fc_thresh)
    )
    return results.sort_values("pval")


def find_shared_signature(
    deg_results: dict,
    sex_genes: list,
    unannotated_prefixes: list,
    min_datasets: int = 2,
) -> pd.DataFrame:
    sig_genes = {
        geo_id: set(df[df["significant"]].index)
        for geo_id, df in deg_results.items()
    }

    # Genes significant in at least min_datasets
    all_genes = set().union(*sig_genes.values())
    shared = {
        g for g in all_genes
        if sum(g in sig_genes[gid] for gid in sig_genes) >= min_datasets
    }

    # Remove sex-linked and unannotated
    shared = {
        g for g in shared
        if g not in sex_genes
        and not any(g.startswith(p) for p in unannotated_prefixes)
    }

    # Build summary table
    geo_ids = list(deg_results.keys())
    rows = []
    for gene in sorted(shared):
        row = {"gene": gene}
        for geo_id in geo_ids:
            df = deg_results[geo_id]
            if gene in df.index:
                row[f"{geo_id}_log2fc"] = df.loc[gene, "log2fc"]
                row[f"{geo_id}_pval"]   = df.loc[gene, "pval"]
                row[f"{geo_id}_sig"]    = df.loc[gene, "significant"]
        rows.append(row)

    shared_df = pd.DataFrame(rows).set_index("gene")

    # Direction consistency
    fc_cols = [f"{g}_log2fc" for g in geo_ids]
    shared_df["direction_consistent"] = shared_df[fc_cols].apply(
        lambda r: all(v > 0 for v in r.dropna()) or all(v < 0 for v in r.dropna()),
        axis=1
    )

    return shared_df


# --- Snakemake entry point ---
geo_ids    = list(snakemake.params.datasets.keys())
pval_thresh   = snakemake.params.pval_thresh
log2fc_thresh = snakemake.params.log2fc_thresh
sex_genes     = snakemake.params.sex_genes
unannotated   = snakemake.params.unannotated_prefixes

deg_results = {}
for i, geo_id in enumerate(geo_ids):
    counts = pd.read_parquet(snakemake.input.counts[i])
    labels = pd.read_csv(snakemake.input.labels[i], index_col=0).squeeze()

    result = run_deg_analysis(counts, labels, pval_thresh, log2fc_thresh)
    deg_results[geo_id] = result

    # Save per-dataset DEGs
    result.to_csv(snakemake.output.degs[i])
    n_sig = result["significant"].sum()
    print(f"{geo_id}: {n_sig} DEGs (pval < {pval_thresh}, |log2fc| >= {log2fc_thresh})")

# Shared signature
shared_df = find_shared_signature(deg_results, sex_genes, unannotated)
shared_df.to_csv(snakemake.output.shared)
print(f"Shared signature: {len(shared_df)} genes "
      f"({shared_df['direction_consistent'].sum()} direction-consistent)")
