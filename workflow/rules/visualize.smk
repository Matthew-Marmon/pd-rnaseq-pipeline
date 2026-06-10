rule visualize:
    input:
        counts = expand("results/{geo_id}/normalized_counts.parquet",
                        geo_id=config["datasets"]),
        labels = expand("results/{geo_id}/labels.csv",
                        geo_id=config["datasets"]),
        degs   = expand("results/{geo_id}/degs.csv",
                        geo_id=config["datasets"]),
        model  = "results/svm_model.joblib",
    output:
        volcano = "figures/volcano_plots.png",
        batch   = "figures/batch_effect_diagnosis.png",
        summary = "figures/pd_classification_summary.png",
    params:
        datasets    = config["datasets"],
        figures_dir = config["figures_dir"],
    script:
        "../scripts/visualize.py"
