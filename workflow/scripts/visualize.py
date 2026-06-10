"""
visualize.py
------------
Generates all figures:
  1. Volcano plots (one per dataset)
  2. Batch effect diagnosis PCA (3-panel)
  3. Classification summary (PCA, t-SNE, ROC, feature weights)

Snakemake inputs/outputs:
  snakemake.input.counts   — list of normalized count parquets
  snakemake.input.labels   — list of label CSVs
  snakemake.input.degs     — list of per-dataset DEG CSVs
  snakemake.input.model    — fitted model joblib
  snakemake.output.volcano — volcano plot PNG
  snakemake.output.batch   — batch diagnosis PNG
  snakemake.output.summary — classification summary PNG
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc


# ── helpers ──────────────────────────────────────────────────────────────────

def load_datasets(counts_paths, labels_paths, geo_ids):
    datasets = {}
    for geo_id, cp, lp in zip(geo_ids, counts_paths, labels_paths):
        counts = pd.read_parquet(cp)
        labels = pd.read_csv(lp, index_col=0).squeeze()
        datasets[geo_id] = {"counts": counts, "labels": labels}
    return datasets


def build_ml_matrix(datasets, deg_paths, geo_ids):
    sex_genes   = {"RPS4Y1", "DDX3Y", "KDM5D", "XIST", "TXLNGY"}
    unannotated = ["RP11-", "RP5-", "LOC", "AC0"]

    all_degs = set()
    for dp in deg_paths:
        df = pd.read_csv(dp, index_col=0)
        all_degs.update(df[df["significant"]].index.tolist())
    all_degs = {g for g in all_degs
                if g not in sex_genes
                and not any(g.startswith(p) for p in unannotated)}

    Xs, ys, origins = [], [], []
    for geo_id in geo_ids:
        counts = datasets[geo_id]["counts"]
        labels = datasets[geo_id]["labels"]
        log2c  = np.log2(counts + 1.0)
        avail  = [g for g in all_degs if g in log2c.index]
        sub    = log2c.loc[avail].T
        labels = labels[sub.index]
        valid  = labels.notna()
        Xs.append(sub[valid])
        ys.append(labels[valid])
        origins.extend([geo_id] * valid.sum())

    X = pd.concat(Xs).fillna(0.0)
    y = pd.concat(ys).astype(int).values
    return X.values, y, np.array(origins), list(X.columns)


# ── figure 1: volcano plots ───────────────────────────────────────────────────

def plot_volcanos(datasets, deg_paths, geo_ids, out_path):
    dataset_labels = {
        "GSE6613":  "GSE6613 (GPL96, n=105)",
        "GSE7621":  "GSE7621 (GPL570, n=25)",
        "GSE20141": "GSE20141 (GPL570, n=18)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, geo_id, deg_path in zip(axes, geo_ids, deg_paths):
        df = pd.read_csv(deg_path, index_col=0).copy()
        df = df[df["pval"].notna() & df["log2fc"].notna()]
        df["-log10p"] = -np.log10(df["pval"] + 1e-300)

        up   = df["significant"] & (df["log2fc"] > 0)
        down = df["significant"] & (df["log2fc"] < 0)
        ns   = ~df["significant"]

        ax.scatter(df.loc[ns,   "log2fc"], df.loc[ns,   "-log10p"],
                   c="#cccccc", s=8, alpha=0.5, linewidths=0)
        ax.scatter(df.loc[up,   "log2fc"], df.loc[up,   "-log10p"],
                   c="#DD8452", s=12, alpha=0.8, linewidths=0,
                   label=f"Up ({up.sum()})")
        ax.scatter(df.loc[down, "log2fc"], df.loc[down, "-log10p"],
                   c="#4C72B0", s=12, alpha=0.8, linewidths=0,
                   label=f"Down ({down.sum()})")

        ax.axhline(-np.log10(0.05), color="black", lw=0.8, ls="--", alpha=0.5)
        ax.axvline( 0.585, color="black", lw=0.8, ls="--", alpha=0.5)
        ax.axvline(-0.585, color="black", lw=0.8, ls="--", alpha=0.5)

        top5 = df[df["significant"]].nsmallest(5, "pval")
        for gene, row in top5.iterrows():
            ax.annotate(gene, (row["log2fc"], row["-log10p"]),
                        fontsize=7, ha="center", va="bottom",
                        xytext=(0, 3), textcoords="offset points")

        ax.set_title(dataset_labels.get(geo_id, geo_id), fontsize=10)
        ax.set_xlabel("log₂ Fold Change")
        if ax is axes[0]:
            ax.set_ylabel("-log₁₀(p-value)")
        ax.legend(fontsize=8, framealpha=0.5)

    plt.suptitle("Differential Expression: Parkinson's vs Control", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ── figure 2: batch effect diagnosis ─────────────────────────────────────────

def plot_batch_diagnosis(X_scaled, y, origins, out_path):
    dataset_colors = {
        "GSE6613":  "#2ecc71",
        "GSE7621":  "#e74c3c",
        "GSE20141": "#3498db",
    }

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    X_corrected = X_scaled.copy()
    for geo_id in np.unique(origins):
        mask = origins == geo_id
        X_corrected[mask] -= X_corrected[mask].mean(axis=0)

    pca2 = PCA(n_components=2, random_state=42)
    X_pca2 = pca2.fit_transform(X_corrected)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: by dataset
    ax = axes[0]
    for geo_id, color in dataset_colors.items():
        mask = origins == geo_id
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=color, alpha=0.7, s=40, label=geo_id, edgecolors="none")
    ax.set_title("PCA — colored by dataset")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.legend(framealpha=0.5)

    # Panel 2: by label
    ax = axes[1]
    for label, color, name in [(0, "#4C72B0", "Control"), (1, "#DD8452", "PD")]:
        mask = y == label
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=color, alpha=0.7, s=40, label=name, edgecolors="none")
    ax.set_title("PCA — colored by label")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.legend(framealpha=0.5)

    # Panel 3: after correction
    ax = axes[2]
    for label, color, name in [(0, "#4C72B0", "Control"), (1, "#DD8452", "PD")]:
        mask = y == label
        ax.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
                   c=color, alpha=0.7, s=40, label=name, edgecolors="none")
    ax.set_title("PCA — after mean-centering per dataset")
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.legend(framealpha=0.5)

    plt.suptitle("Batch Effect Diagnosis", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ── figure 3: classification summary ─────────────────────────────────────────

def plot_classification_summary(X_corrected, y, model_path, feature_names, out_path):
    artifact = joblib.load(model_path)
    clf      = artifact["model"]

    fig = plt.figure(figsize=(14, 11))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    # PCA
    ax1  = fig.add_subplot(gs[0, 0])
    pca  = PCA(n_components=2, random_state=42)
    Xp   = pca.fit_transform(X_corrected)
    for label, color, name in [(0, "#4C72B0", "Control"), (1, "#DD8452", "PD")]:
        mask = y == label
        ax1.scatter(Xp[mask, 0], Xp[mask, 1],
                    c=color, alpha=0.7, s=40, label=name, edgecolors="none")
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax1.set_title("PCA — batch-corrected feature space")
    ax1.legend(framealpha=0.5)

    # t-SNE
    ax2  = fig.add_subplot(gs[0, 1])
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    Xt   = tsne.fit_transform(X_corrected)
    for label, color, name in [(0, "#4C72B0", "Control"), (1, "#DD8452", "PD")]:
        mask = y == label
        ax2.scatter(Xt[mask, 0], Xt[mask, 1],
                    c=color, alpha=0.7, s=40, label=name, edgecolors="none")
    ax2.set_title("t-SNE — batch-corrected feature space")
    ax2.legend(framealpha=0.5)

    # ROC curve (5-fold CV)
    ax3 = fig.add_subplot(gs[1, 0])
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    svm_cv = SVC(kernel=clf.kernel, C=clf.C, probability=True, random_state=42)
    for train, test in cv.split(X_corrected, y):
        svm_cv.fit(X_corrected[train], y[train])
        probs = svm_cv.predict_proba(X_corrected[test])[:, 1]
        fpr, tpr, _ = roc_curve(y[test], probs)
        tprs.append(np.interp(mean_fpr, fpr, tpr))

    mean_tpr = np.mean(tprs, axis=0)
    std_tpr  = np.std(tprs, axis=0)
    mean_auc = auc(mean_fpr, mean_tpr)

    ax3.plot(mean_fpr, mean_tpr, color="#DD8452", lw=2,
             label=f"Mean ROC (AUC = {mean_auc:.2f})")
    ax3.fill_between(mean_fpr, mean_tpr - std_tpr, mean_tpr + std_tpr,
                     alpha=0.2, color="#DD8452", label="±1 std")
    ax3.plot([0, 1], [0, 1], "k--", lw=1)
    ax3.set_xlabel("False Positive Rate")
    ax3.set_ylabel("True Positive Rate")
    ax3.set_title("ROC Curve (5-fold CV)")
    ax3.legend(framealpha=0.5)

    # Top 20 feature weights
    ax4 = fig.add_subplot(gs[1, 1])
    coefs    = clf.coef_[0]
    feat_df  = pd.DataFrame({"gene": feature_names, "weight": coefs})
    top20    = feat_df.reindex(feat_df["weight"].abs().nlargest(20).index)
    top20    = top20.sort_values("weight")
    colors   = ["#4C72B0" if w < 0 else "#DD8452" for w in top20["weight"]]
    ax4.barh(top20["gene"], top20["weight"], color=colors)
    ax4.axvline(0, color="black", lw=0.8)
    ax4.set_title("Top 20 SVM Feature Weights")
    ax4.set_xlabel("Weight (positive = PD, negative = Control)")

    plt.suptitle("Parkinson's Disease Classification — Linear SVM", fontsize=13, y=1.01)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ── entry point ───────────────────────────────────────────────────────────────

geo_ids  = list(snakemake.params.datasets.keys())
datasets = load_datasets(snakemake.input.counts, snakemake.input.labels, geo_ids)

X_raw, y, origins, feature_names = build_ml_matrix(
    datasets, snakemake.input.degs, geo_ids
)

scaler      = StandardScaler()
X_scaled    = scaler.fit_transform(X_raw)
X_corrected = X_scaled.copy()
for geo_id in np.unique(origins):
    mask = origins == geo_id
    X_corrected[mask] -= X_corrected[mask].mean(axis=0)

Path(snakemake.params.figures_dir).mkdir(parents=True, exist_ok=True)

plot_volcanos(datasets, snakemake.input.degs, geo_ids, snakemake.output.volcano)
plot_batch_diagnosis(X_scaled, y, origins, snakemake.output.batch)
plot_classification_summary(X_corrected, y, snakemake.input.model,
                            feature_names, snakemake.output.summary)
