rule download_geo:
    output:
        counts = "results/{geo_id}/raw_counts.parquet",
        labels = "results/{geo_id}/labels.csv",
    params:
        data_dir = config["data_dir"],
    script:
        "../scripts/download.py"
