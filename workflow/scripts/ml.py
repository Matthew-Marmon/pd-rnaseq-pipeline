"""
ml.py
-----
Combines all datasets, applies batch mean-centering correction,
trains SVM and MLP classifiers with stratified 5-fold CV.

Snakemake inputs/outputs:
  snakemake.input.counts  — list of normalized count parquets
  snakemake.input.labels  — list of label CSVs
  snakemake.input.degs    — list of per-dataset DEG CSVs
  snakemake.output.metrics — CSV of cross-validated model metrics
  snakemake.output.model   — fitted SVM pipeline (joblib)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline


def build_ml_dataset(counts_paths, labels_paths, deg_paths, geo_ids):
    """Combine datasets using all DEG features, return X, y, origins."""

    # Collect all significant DEGs across datasets
    all_degs = set()
    sex_genes = {"RPS4Y1", "DDX3Y", "KDM5D", "XIST", "TXLNGY"}
    unannotated = ["RP11-", "RP5-", "LOC", "AC0"]

    for deg_path in deg_paths:
        df = pd.read_csv(deg_path, index_col=0)
        sig = df[df["significant"]].index.tolist()
        all_degs.update(sig)

    all_degs = {
        g for g in all_degs
        if g not in sex_genes
        and not any(g.startswith(p) for p in unannotated)
    }

    Xs, ys, origins = [], [], []
    for geo_id, counts_path, labels_path in zip(geo_ids, counts_paths, labels_paths):
        counts = pd.read_parquet(counts_path)
        labels = pd.read_csv(labels_path, index_col=0).squeeze()

        log2_counts = np.log2(counts + 1.0)
        available   = [g for g in all_degs if g in log2_counts.index]
        subset      = log2_counts.loc[available].T

        labels = labels[subset.index]
        valid  = labels.notna()
        subset = subset[valid]
        labels = labels[valid]

        Xs.append(subset)
        ys.append(labels)
        origins.extend([geo_id] * len(labels))

    X = pd.concat(Xs, axis=0).fillna(0.0)
    y = pd.concat(ys).astype(int).values

    print(f"Combined: {X.shape[0]} samples x {X.shape[1]} features | "
          f"{(y==1).sum()} PD, {(y==0).sum()} control")

    return X.values, y, np.array(origins), list(X.columns)


def batch_correct(X, origins):
    """Mean-center each dataset independently."""
    X_corrected = X.copy()
    for geo_id in np.unique(origins):
        mask = origins == geo_id
        X_corrected[mask] -= X_corrected[mask].mean(axis=0)
    return X_corrected


# --- Snakemake entry point ---
geo_ids = list(snakemake.params.datasets.keys())
cfg_svm = snakemake.params.svm
cfg_mlp = snakemake.params.mlp
n_splits    = snakemake.params.n_splits
random_state = snakemake.params.random_state

X_raw, y, origins, feature_names = build_ml_dataset(
    snakemake.input.counts,
    snakemake.input.labels,
    snakemake.input.degs,
    geo_ids
)

# Scale then batch correct
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
X_corrected = batch_correct(X_scaled, origins)

cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

models = {
    "SVM": SVC(
        kernel=cfg_svm["kernel"],
        C=cfg_svm["C"],
        probability=True,
        random_state=random_state
    ),
    "MLP": MLPClassifier(
        hidden_layer_sizes=tuple(cfg_mlp["hidden_layer_sizes"]),
        max_iter=cfg_mlp["max_iter"],
        random_state=random_state,
        early_stopping=True
    ),
}

records = []
for name, clf in models.items():
    scores = cross_validate(
        clf, X_corrected, y, cv=cv,
        scoring=["accuracy", "f1", "roc_auc"],
    )
    record = {
        "model":    name,
        "accuracy": scores["test_accuracy"].mean(),
        "acc_std":  scores["test_accuracy"].std(),
        "f1":       scores["test_f1"].mean(),
        "roc_auc":  scores["test_roc_auc"].mean(),
    }
    records.append(record)
    print(f"{name}: acc={record['accuracy']:.3f}±{record['acc_std']:.3f} "
          f"f1={record['f1']:.3f} auc={record['roc_auc']:.3f}")

# Save metrics
metrics_df = pd.DataFrame(records)
metrics_df.to_csv(snakemake.output.metrics, index=False)

# Fit and save final SVM on full corrected data
final_svm = SVC(kernel=cfg_svm["kernel"], C=cfg_svm["C"],
                probability=True, random_state=random_state)
final_svm.fit(X_corrected, y)
joblib.dump({"model": final_svm, "scaler": scaler,
             "feature_names": feature_names}, snakemake.output.model)
print("Saved model and metrics.")
