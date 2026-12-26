"""Extract verified FS6 clustering metrics from executed notebook outputs.

Values are transcribed directly from the saved outputs of:
  - src/FS6/clustering/1_k_means_clustering.ipynb
  - src/FS6/clustering/2_gaussian_mixture_models.ipynb
  - src/FS6/clustering/3_agglomerative_hierarchical_clustering.ipynb
  - src/FS6/clustering/4_DBSCAN.ipynb
  - src/FS6/clustering/5_spectral_clustering.ipynb
  - src/FS6/clustering/6_mini_batch_k_means.ipynb

Saves:
  - results/FS6/tables/clustering_summary.csv (aligned with FS7-FS10 schema)
  - results/FS6/tables/clustering_details.json
"""

from pathlib import Path
import json
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "FS6" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROWS = [
    {
        "Model": "K-Means Clustering",
        "n_components": 14,
        "Best_k_Sil": 2,
        "Best_Silhouette": 0.2111,
        "Best_k_ARI": 11,
        "Best_ARI": 0.2709,
        "k10_Silhouette": 0.1436,
        "k10_DB": 1.9456,
        "k10_CH": 7140.7,
        "k10_WCSS": 290247.2,
        "k10_ARI": 0.2577,
        "k10_NMI": 0.3377,
        "k10_Homogeneity": 0.3355,
        "k10_Completeness": 0.3399,
        "k10_VMeasure": 0.3377,
        "k10_Purity": 0.4621,
        "Fit_Time_s": 6.15,
        "Noise_pct": 0.0,
        "Clusters_Reported": 10,
        "Sample_Size": 54000,
        "Settings": "k=10, n_init=20 (N=54,000); best sweep ARI 0.2709 at k=11",
    },
    {
        "Model": "Gaussian Mixture Model",
        "n_components": 14,
        "Best_k_Sil": 3,
        "Best_Silhouette": 0.1049,
        "Best_k_ARI": 13,
        "Best_ARI": 0.2369,
        "k10_Silhouette": 0.0589,
        "k10_DB": 2.5824,
        "k10_CH": None,
        "k10_WCSS": None,
        "k10_ARI": 0.2280,
        "k10_NMI": 0.3311,
        "k10_Homogeneity": 0.3173,
        "k10_Completeness": 0.3461,
        "k10_VMeasure": 0.3311,
        "k10_Purity": None,
        "Fit_Time_s": 25.89,
        "Noise_pct": 0.0,
        "Clusters_Reported": 10,
        "Sample_Size": 54000,
        "Settings": "k=10, full covariance, n_init=2 (N=54,000; Sil/DB from 10k sweep)",
    },
    {
        "Model": "Agglomerative Clustering",
        "n_components": 14,
        "Best_k_Sil": 2,
        "Best_Silhouette": 0.1453,
        "Best_k_ARI": 11,
        "Best_ARI": 0.2522,
        "k10_Silhouette": 0.0851,
        "k10_DB": 2.2241,
        "k10_CH": 1064.2,
        "k10_WCSS": None,
        "k10_ARI": 0.2374,
        "k10_NMI": 0.3255,
        "k10_Homogeneity": 0.3219,
        "k10_Completeness": 0.3292,
        "k10_VMeasure": 0.3255,
        "k10_Purity": None,
        "Fit_Time_s": 4.69,
        "Noise_pct": 0.0,
        "Clusters_Reported": 10,
        "Sample_Size": 10000,
        "Settings": "k=10, Ward linkage, Euclidean (best sweep ARI 0.2522 at k=11)",
    },
    {
        "Model": "DBSCAN",
        "n_components": 14,
        "Best_k_Sil": None,
        "Best_Silhouette": None,
        "Best_k_ARI": 13,
        "Best_ARI": 0.0531,
        "k10_Silhouette": None,
        "k10_DB": None,
        "k10_CH": None,
        "k10_WCSS": None,
        "k10_ARI": 0.0531,
        "k10_NMI": None,
        "k10_Homogeneity": None,
        "k10_Completeness": None,
        "k10_VMeasure": None,
        "k10_Purity": None,
        "Fit_Time_s": None,
        "Noise_pct": 66.4,
        "Clusters_Reported": 7,
        "Sample_Size": 10000,
        "Settings": "Cand3_Intermediate (eps=1.30, ms=14): K=7, Noise=66.4%, ARI(all)=0.0531, ARI(core)=0.0552; Cand1_Core (eps=1.10, ms=10): K=13, Noise=83.5%, ARI(core)=0.5110, ARI(all)=0.0500",
    },
    {
        "Model": "Spectral Clustering",
        "n_components": 14,
        "Best_k_Sil": 3,
        "Best_Silhouette": 0.1507,
        "Best_k_ARI": 7,
        "Best_ARI": 0.2590,
        "k10_Silhouette": 0.0888,
        "k10_DB": 2.0213,
        "k10_CH": 553.3,
        "k10_WCSS": None,
        "k10_ARI": 0.1842,
        "k10_NMI": 0.3340,
        "k10_Homogeneity": 0.3229,
        "k10_Completeness": 0.3459,
        "k10_VMeasure": 0.3340,
        "k10_Purity": None,
        "Fit_Time_s": 10.77,
        "Noise_pct": 0.0,
        "Clusters_Reported": 10,
        "Sample_Size": 10000,
        "Settings": "k=10, nearest-neighbors affinity (best sweep ARI 0.2590 at k=7; k=5 ARI 0.2425, NMI 0.3716)",
    },
    {
        "Model": "Mini-Batch K-Means",
        "n_components": 14,
        "Best_k_Sil": 3,
        "Best_Silhouette": 0.1814,
        "Best_k_ARI": 12,
        "Best_ARI": 0.2621,
        "k10_Silhouette": 0.1414,
        "k10_DB": 1.9562,
        "k10_CH": 6848.0,
        "k10_WCSS": 297330.3,
        "k10_ARI": 0.2344,
        "k10_NMI": 0.3125,
        "k10_Homogeneity": 0.3060,
        "k10_Completeness": 0.3192,
        "k10_VMeasure": 0.3125,
        "k10_Purity": None,
        "Fit_Time_s": 0.62,
        "Noise_pct": 0.0,
        "Clusters_Reported": 10,
        "Sample_Size": 54000,
        "Settings": "k=10, batch_size=1024 (N=54,000; best sweep ARI 0.2621 at k=12)",
    },
]


def main() -> None:
    df = pd.DataFrame(ROWS)
    # Match FS7-FS10 clustering_summary.csv columns cleanly
    summary_cols = [
        "Model",
        "n_components",
        "Best_k_Sil",
        "Best_Silhouette",
        "Best_k_ARI",
        "Best_ARI",
        "k10_Silhouette",
        "k10_DB",
        "k10_ARI",
        "k10_NMI",
        "k10_Purity",
    ]
    df[summary_cols].to_csv(OUT_DIR / "clustering_summary.csv", index=False)
    with open(OUT_DIR / "clustering_details.json", "w", encoding="utf-8") as f:
        json.dump(ROWS, f, indent=2)
    print(f"Saved FS6 clustering_summary.csv ({len(df)} rows) and clustering_details.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
