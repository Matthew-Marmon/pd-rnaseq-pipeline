configfile: "config/config.yaml"

include: "workflow/rules/download.smk"
include: "workflow/rules/preprocess.smk"
include: "workflow/rules/deg.smk"
include: "workflow/rules/ml.smk"
include: "workflow/rules/visualize.smk"


rule all:
    input:
        # Figures are the final outputs — Snakemake works backwards from here
        "figures/volcano_plots.png",
        "figures/batch_effect_diagnosis.png",
        "figures/pd_classification_summary.png",
        "results/model_metrics.csv",
        "results/shared_signature.csv",
