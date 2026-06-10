rule deg_analysis:
    input:
        counts = expand("results/{geo_id}/normalized_counts.parquet",
                        geo_id=config["datasets"]),
        labels = expand("results/{geo_id}/labels.csv",
                        geo_id=config["datasets"]),
    output:
        degs   = expand("results/{geo_id}/degs.csv",
                        geo_id=config["datasets"]),
        shared = "results/shared_signature.csv",
    params:
        datasets            = config["datasets"],
        pval_thresh         = config["deg"]["pval_thresh"],
        log2fc_thresh       = config["deg"]["log2fc_thresh"],
        sex_genes           = config["sex_genes"],
        unannotated_prefixes = config["unannotated_prefixes"],
    script:
        "../scripts/deg.py"
