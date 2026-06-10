rule classify:
    input:
        counts = expand("results/{geo_id}/normalized_counts.parquet",
                        geo_id=config["datasets"]),
        labels = expand("results/{geo_id}/labels.csv",
                        geo_id=config["datasets"]),
        degs   = expand("results/{geo_id}/degs.csv",
                        geo_id=config["datasets"]),
    output:
        metrics = "results/model_metrics.csv",
        model   = "results/svm_model.joblib",
    params:
        datasets     = config["datasets"],
        n_splits     = config["ml"]["n_splits"],
        random_state = config["ml"]["random_state"],
        svm          = config["ml"]["svm"],
        mlp          = config["ml"]["mlp"],
    script:
        "../scripts/ml.py"
