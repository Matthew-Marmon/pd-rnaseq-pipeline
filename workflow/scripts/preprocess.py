"""
preprocess.py
-------------
Maps Affymetrix probe IDs to gene symbols, collapses duplicates by mean,
and applies quantile normalization.

Snakemake inputs/outputs:
  snakemake.input.counts    — raw counts parquet
  snakemake.params.platform — GPL platform ID
  snakemake.params.data_dir — GEOparse cache dir
  snakemake.output.counts   — normalized counts parquet
"""

import GEOparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import rankdata


def map_probes_to_genes(counts: pd.DataFrame, platform_id: str, data_dir: str) -> pd.DataFrame:
    gpl = GEOparse.get_GEO(geo=platform_id, destdir=data_dir, silent=True)

    annot = gpl.table[["ID", "Gene Symbol"]].copy()
    annot = annot[annot["Gene Symbol"].notna()]
    annot = annot[annot["Gene Symbol"].str.strip() != ""]
    annot = annot[~annot["Gene Symbol"].str.contains("///")]
    annot = annot.set_index("ID")["Gene Symbol"].str.strip()

    mapped = counts[counts.index.isin(annot.index)].copy()
    mapped.index = annot[mapped.index]
    mapped = mapped.groupby(mapped.index).mean()

    return mapped


def quantile_normalize(df: pd.DataFrame) -> pd.DataFrame:
    arr = df.values.astype(float)
    rank_mean = np.mean(np.sort(arr, axis=0), axis=1)

    normalized = np.empty_like(arr)
    for i in range(arr.shape[1]):
        ranks = rankdata(arr[:, i], method="min").astype(int) - 1
        normalized[:, i] = rank_mean[ranks]

    return pd.DataFrame(normalized, index=df.index, columns=df.columns)


# --- Snakemake entry point ---
counts    = pd.read_parquet(snakemake.input.counts)
platform  = snakemake.params.platform
data_dir  = snakemake.params.data_dir

mapped = map_probes_to_genes(counts, platform, data_dir)
normed = quantile_normalize(mapped)

normed.to_parquet(snakemake.output.counts)

print(f"Preprocessed: {mapped.shape[0]} genes, {normed.shape[1]} samples")
