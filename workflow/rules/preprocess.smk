rule preprocess:
    input:
        counts = "results/{geo_id}/raw_counts.parquet",
    output:
        counts = "results/{geo_id}/normalized_counts.parquet",
    params:
        platform = lambda wc: config["datasets"][wc.geo_id],
        data_dir = config["data_dir"],
    script:
        "../scripts/preprocess.py"
