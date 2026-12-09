
import numpy as np
import pandas as pd
import time

from pathlib import Path
from sklearn.cluster import (
    KMeans,
    MiniBatchKMeans,
    AgglomerativeClustering,
    SpectralClustering,
    DBSCAN
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score
)


def run_clustering():
    data = np.load("data/features/a1/raw784.npz")

    X, _, y, _ = train_test_split(
        data["X_train"],
        data["y_train"],
        train_size=3000,
        stratify=data["y_train"],
        random_state=42
    )

    models = {
        "K-Means": KMeans(
            n_clusters=10, n_init=10, random_state=42
        ),
        "Mini-Batch K-Means": MiniBatchKMeans(
            n_clusters=10, random_state=42
        ),
        "Agglomerative": AgglomerativeClustering(
            n_clusters=10
        ),
        "Spectral": SpectralClustering(
            n_clusters=10,
            affinity="nearest_neighbors",
            random_state=42
        ),
        "GMM": GaussianMixture(
            n_components=10,
            covariance_type="diag",
            random_state=42
        ),
        "DBSCAN": DBSCAN(
            eps=3.0, min_samples=5
        )
    }

    results = []

    for name, model in models.items():
        start = time.perf_counter()
        labels = model.fit_predict(X)
        elapsed = time.perf_counter() - start

        valid = labels != -1
        n_clusters = len(np.unique(labels[valid]))

        row = {
            "Algorithm": name,
            "Clusters": n_clusters,
            "Silhouette Score": np.nan,
            "Davies-Bouldin Index": np.nan,
            "Calinski-Harabasz Index": np.nan,
            "Adjusted Rand Index (ARI)":
                adjusted_rand_score(y, labels),
            "Normalized Mutual Info (NMI)":
                normalized_mutual_info_score(y, labels),
            "Homogeneity": homogeneity_score(y, labels),
            "Completeness": completeness_score(y, labels),
            "V-Measure": v_measure_score(y, labels),
            "Fit Time (s)": elapsed
        }

        if 1 < n_clusters < valid.sum():
            row["Silhouette Score"] = silhouette_score(
                X[valid], labels[valid]
            )
            row["Davies-Bouldin Index"] = davies_bouldin_score(
                X[valid], labels[valid]
            )
            row["Calinski-Harabasz Index"] = (
                calinski_harabasz_score(
                    X[valid], labels[valid]
                )
            )

        results.append(row)
        print(name, n_clusters)

    output = Path("results/a1/tables")
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        output / "clustering_metrics.csv",
        index=False
    )


if __name__ == "__main__":
    run_clustering()
