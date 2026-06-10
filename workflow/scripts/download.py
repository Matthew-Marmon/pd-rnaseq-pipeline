"""
download.py
-----------
Downloads a GEO microarray dataset and saves:
  - counts matrix (genes x samples) as parquet
  - sample labels as CSV

Snakemake inputs/outputs:
  snakemake.wildcards.geo_id  — GEO accession e.g. GSE6613
  snakemake.output.counts     — path to output parquet
  snakemake.output.labels     — path to output CSV
  snakemake.params.data_dir   — directory for GEOparse cache
"""

import GEOparse
import pandas as pd
from pathlib import Path


def geoload(geo: str, data_dir: str) -> dict:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    gse = GEOparse.get_GEO(geo=geo, destdir=data_dir, silent=True)

    # Expression matrix
    df = gse.pivot_samples("VALUE")

    # Sample labels
    label_map = {}
    for gsm_id, gsm in gse.gsms.items():
        chars = gsm.metadata.get("characteristics_ch1", [])
        char_str = " ".join(chars).lower()
        if "parkinson" in char_str:
            label_map[gsm_id] = 1
        elif any(w in char_str for w in ["healthy control", "old control", "control"]):
            label_map[gsm_id] = 0
        else:
            label_map[gsm_id] = float("nan")

    labels = pd.Series(label_map, name="label")

    return {"counts": df, "labels": labels}


# --- Snakemake entry point ---
geo_id   = snakemake.wildcards.geo_id
data_dir = snakemake.params.data_dir

result = geoload(geo_id, data_dir)

result["counts"].to_parquet(snakemake.output.counts)
result["labels"].to_csv(snakemake.output.labels, header=True)

print(f"{geo_id}: saved {result['counts'].shape} matrix, "
      f"{(result['labels']==1).sum()} PD / {(result['labels']==0).sum()} control")
