"""FS1 (RAW 784) Unsupervised Clustering Stage.

Runs 6 clustering algorithms on 3,000 stratified training samples (no labels used
during fitting; labels used strictly post-hoc for external evaluation metrics).
Also generates PCA 2D projection, best contingency heatmap, and comparison plots.
"""

from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.cluster import (
    AgglomerativeClustering,
    DBSCAN,
    KMeans,
    MiniBatchKMeans,
    SpectralClustering,
)
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    confusion_matrix,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors


OUTPUT = Path("results/FS1")


def compute_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred)
    return float(np.sum(np.max(cm, axis=0)) / len(y_true))


def _tune_dbscan(X: np.ndarray) -> tuple[DBSCAN, float, int]:
    """Select eps on a small grid around k-distance percentiles (label-free)."""
    nn = NearestNeighbors(n_neighbors=10).fit(X)
    dists, _ = nn.kneighbors(X)
    k_dists = np.sort(dists[:, -1])
    candidates = sorted(
        {
            round(float(np.percentile(k_dists, q)), 2)
            for q in (25, 40, 55, 70, 85)
        }
    )
    best_eps = candidates[2]
    best_score = -2.0
    best_model = None
    best_ms = 10
    for eps in candidates:
        model = DBSCAN(eps=eps, min_samples=best_ms)
        labels = model.fit_predict(X)
        valid = labels != -1
        n_cl = len(np.unique(labels[valid]))
        noise_frac = 1.0 - float(valid.mean())
        if n_cl >= 2 and noise_frac < 0.90 and valid.sum() > n_cl:
            sil = silhouette_score(X[valid], labels[valid])
            # Prefer non-trivial cluster structure with lower noise
            score = sil - 0.15 * noise_frac
            if score > best_score:
                best_score = score
                best_eps = eps
                best_model = model
    if best_model is None:
        best_model = DBSCAN(eps=best_eps, min_samples=best_ms)
    return best_model, best_eps, best_ms


def run_clustering() -> None:
    data = np.load("data/features/FS1/raw784.npz")
    X, _, y, _ = train_test_split(
        data["X_train"],
        data["y_train"],
        train_size=3000,
        stratify=data["y_train"],
        random_state=42,
    )

    dbscan_model, db_eps, db_ms = _tune_dbscan(X)

    models = {
        "K-Means": (KMeans(n_clusters=10, n_init=10, random_state=42), "k=10, n_init=10"),
        "Mini-Batch K-Means": (
            MiniBatchKMeans(n_clusters=10, batch_size=256, n_init=10, random_state=42),
            "k=10, batch=256, n_init=10",
        ),
        "Agglomerative (Ward)": (
            AgglomerativeClustering(n_clusters=10, linkage="ward"),
            "k=10, ward linkage",
        ),
        "Spectral Clustering": (
            SpectralClustering(
                n_clusters=10,
                affinity="nearest_neighbors",
                n_neighbors=15,
                random_state=42,
            ),
            "k=10, nearest_neighbors (15)",
        ),
        "Gaussian Mixture Model (GMM)": (
            GaussianMixture(n_components=10, covariance_type="diag", random_state=42),
            "k=10, diag covariance",
        ),
        "DBSCAN": (dbscan_model, f"eps={db_eps}, min_samples={db_ms}"),
    }

    tables_dir = OUTPUT / "tables"
    figures_dir = OUTPUT / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    results = []
    label_map = {}

    for name, (model, settings) in models.items():
        print(f"[FS1] Clustering {name} ({settings}) ...", flush=True)
        t0 = time.perf_counter()
        labels = model.fit_predict(X)
        elapsed = time.perf_counter() - t0
        label_map[name] = labels

        valid = labels != -1
        n_clusters = int(len(np.unique(labels[valid])))
        noise_pct = float((~valid).mean() * 100.0)
        wcss = float(model.inertia_) if hasattr(model, "inertia_") else np.nan

        row = {
            "Algorithm": name,
            "Settings": settings,
            "Clusters": n_clusters,
            "Silhouette Score": np.nan,
            "Davies-Bouldin Index": np.nan,
            "Calinski-Harabasz Index": np.nan,
            "WCSS": wcss,
            "Adjusted Rand Index (ARI)": float(adjusted_rand_score(y, labels)),
            "Normalized Mutual Info (NMI)": float(normalized_mutual_info_score(y, labels)),
            "Homogeneity": float(homogeneity_score(y, labels)),
            "Completeness": float(completeness_score(y, labels)),
            "V-Measure": float(v_measure_score(y, labels)),
            "Purity": compute_purity(y, labels),
            "Noise (%)": noise_pct,
            "Fit Time (s)": float(elapsed),
        }

        if 1 < n_clusters < int(valid.sum()):
            row["Silhouette Score"] = float(silhouette_score(X[valid], labels[valid]))
            row["Davies-Bouldin Index"] = float(davies_bouldin_score(X[valid], labels[valid]))
            row["Calinski-Harabasz Index"] = float(calinski_harabasz_score(X[valid], labels[valid]))

        results.append(row)
        print(
            f"  -> K={n_clusters} | Noise={noise_pct:.1f}% | ARI={row['Adjusted Rand Index (ARI)']:.4f} | "
            f"NMI={row['Normalized Mutual Info (NMI)']:.4f} | Sil={row['Silhouette Score']:.4f} | "
            f"Time={elapsed:.2f}s",
            flush=True,
        )

    df = pd.DataFrame(results)
    df.to_csv(tables_dir / "clustering_metrics.csv", index=False)

    # Identify best clustering algorithm by ARI
    best_row = df.sort_values("Adjusted Rand Index (ARI)", ascending=False).iloc[0]
    best_alg = best_row["Algorithm"]
    best_labels = label_map[best_alg]

    # Plot 1: ARI & NMI comparison bar chart
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(df))
    width = 0.36
    b1 = ax.bar(x - width / 2, df["Adjusted Rand Index (ARI)"], width, label="ARI", color="#1F3A5F")
    b2 = ax.bar(x + width / 2, df["Normalized Mutual Info (NMI)"], width, label="NMI", color="#1B998B")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Algorithm"], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(0.75, float(df["Normalized Mutual Info (NMI)"].max()) + 0.12))
    ax.set_title("FS1 (Raw 784D) — Unsupervised Clustering Comparison (3,000 Stratified Samples)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "clustering_comparison.png", dpi=200)
    plt.close(fig)

    # Plot 2: Best clustering PCA 2D projection (True Digit vs Best Cluster)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    sc0 = axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="tab10", s=10, alpha=0.72)
    axes[0].set_title("True Digit Labels (PCA 2D)")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    fig.colorbar(sc0, ax=axes[0], ticks=range(10), fraction=0.046, pad=0.04)

    sc1 = axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=best_labels, cmap="tab10", s=10, alpha=0.72)
    axes[1].set_title(
        f"Best Clustering: {best_alg}\nARI={best_row['Adjusted Rand Index (ARI)']:.3f}, "
        f"NMI={best_row['Normalized Mutual Info (NMI)']:.3f}"
    )
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.suptitle("FS1 (Raw 784D) — 2D PCA Projection of True Digits vs. Discovered Clusters", y=1.01)
    fig.tight_layout()
    fig.savefig(figures_dir / "clustering_pca_umap_2d.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Contingency heatmap (cluster x true digit) for best algorithm
    ct = pd.crosstab(pd.Series(best_labels, name="Cluster"), pd.Series(y, name="True Digit"))
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    sns.heatmap(ct_pct, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "% of cluster"})
    ax.set_title(f"FS1 (Raw 784D) — Cluster Purity Contingency Matrix ({best_alg}, k={int(best_row['Clusters'])})")
    fig.tight_layout()
    fig.savefig(figures_dir / "clustering_contingency_best.png", dpi=200)
    plt.close(fig)

    print(f"[FS1] Clustering complete. Best by ARI: {best_alg} ({best_row['Adjusted Rand Index (ARI)']:.4f})", flush=True)


if __name__ == "__main__":
    run_clustering()
