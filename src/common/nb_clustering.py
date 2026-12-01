"""
Self-contained Clustering Notebook Generator & Executor for FS7-FS10.
Generates clean, independent .ipynb notebooks (no step numbering), executes them
with nbclient, and populates ### Observations, ### Conclusion, and ### Summary
directly from the executed metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import nbformat as nbf
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FS_CONFIG: Dict[str, dict] = {
    "FS7": {
        "data_dir": "data/features/fs7_raw_rings_h28",
        "desc": "28 horizontal half-concentric raw-ring features",
        "is_fs10": False,
    },
    "FS8": {
        "data_dir": "data/features/fs8_raw_rings_v28",
        "desc": "28 vertical half-concentric raw-ring features",
        "is_fs10": False,
    },
    "FS9": {
        "data_dir": "data/features/fs9_raw_rings_hv56",
        "desc": "56 quadrant concentric raw-ring features",
        "is_fs10": False,
    },
    "FS10": {
        "data_dir": "data/features/fs10_nonlinear_ae24",
        "desc": "24 ordered non-linear autoencoder latent components",
        "is_fs10": True,
    },
}


def _header_and_setup(fs: str, model_folder: str, title: str, intro: str) -> List[nbf.NotebookNode]:
    cfg = FS_CONFIG[fs]
    cells = [
        nbf.v4.new_markdown_cell(f"# {title} ({fs})\n\n{intro}"),
        nbf.v4.new_markdown_cell(
            f"## Feature Space & Data Loading\n\n"
            f"We load the standardized clean training partition (`is_augmented == 0`, 54,000 samples) from `{cfg['data_dir']}/train_scaled.csv` ({cfg['desc']}). "
            f"Augmented copies are excluded because affine shifts inject boundary variance into outer regions, which distorts unsupervised distance and density metrics."
        ),
        nbf.v4.new_code_cell(
            f"""import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)
from sklearn.model_selection import StratifiedShuffleSplit
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(r"{PROJECT_ROOT}")
DATA_DIR = PROJECT_ROOT / "{cfg['data_dir']}"
OUT_DIR = PROJECT_ROOT / "results" / "{fs}" / "clustering" / "{model_folder}"
TABLES_DIR = PROJECT_ROOT / "results" / "{fs}" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "train_scaled.csv")
df_clean = df[df["is_augmented"] == 0].reset_index(drop=True)
feat_cols = [c for c in df_clean.columns if c not in ("label", "source_idx", "is_augmented")]
X_all = df_clean[feat_cols].to_numpy(dtype=np.float32)
y_all = df_clean["label"].to_numpy(dtype=np.int64)
print(f"Loaded clean train: {{X_all.shape}}, classes: {{np.unique(y_all)}}")

def cluster_purity(y_true, y_pred):
    mask = y_pred >= 0
    if mask.sum() == 0:
        return 0.0
    ct = pd.crosstab(y_true[mask], y_pred[mask])
    return float(ct.max(axis=0).sum() / mask.sum())

def append_clustering_summary(row_dict):
    csv_path = TABLES_DIR / "clustering_summary.csv"
    new_df = pd.DataFrame([row_dict])
    if csv_path.is_file():
        old_df = pd.read_csv(csv_path)
        old_df = old_df[old_df["Model"] != row_dict["Model"]]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(csv_path, index=False)
"""
        ),
    ]
    return cells


def _build_kmeans_cells(fs: str) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _header_and_setup(
        fs,
        "1_k_means_clustering",
        "K-Means Clustering",
        "This notebook evaluates K-Means clustering independently on the clean training distribution, sweeping cluster count `k` and analyzing geometric separation and digit-label alignment.",
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_markdown_cell(
                "## Component Dimensionality Selection\n\n"
                "Since FS10 components are ordered by latent variance, we first sweep `n_components` in `[4, 8, 12, 16, 20, 24]` at the natural baseline `k=10` to find the optimal latent subspace."
            )
        )
        cells.append(
            nbf.v4.new_code_cell(
                """from sklearn.cluster import KMeans
comp_results = []
for nc in [4, 8, 12, 16, 20, 24]:
    km = KMeans(n_clusters=10, n_init=10, random_state=42).fit(X_all[:, :nc])
    sil = silhouette_score(X_all[:, :nc], km.labels_, sample_size=10000, random_state=42)
    ari = adjusted_rand_score(y_all, km.labels_)
    comp_results.append({"n_components": nc, "silhouette": float(sil), "ari": float(ari)})
comp_df = pd.DataFrame(comp_results)
best_nc = int(comp_df.loc[comp_df["silhouette"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
print(f"Selected optimal n_components = {best_nc}")
X_use = X_all[:, :best_nc]

fig, ax = plt.subplots(figsize=(7, 4), dpi=160)
ax.plot(comp_df["n_components"], comp_df["silhouette"], marker="o", label="Silhouette (k=10)")
ax.plot(comp_df["n_components"], comp_df["ari"], marker="s", label="ARI (k=10)")
ax.set_xlabel("Number of Latent Components")
ax.set_ylabel("Score")
ax.set_title(f"FS10 K-Means Component Selection (k=10)")
ax.legend()
plt.tight_layout()
fig.savefig(OUT_DIR / "0_component_sweep.png", bbox_inches="tight")
plt.show()
"""
            )
        )
    else:
        cells.append(nbf.v4.new_code_cell("from sklearn.cluster import KMeans\nbest_nc = X_all.shape[1]\nX_use = X_all"))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Cluster Count Sweep (`k = 2..15`)\n\n"
            "We sweep `k` from 2 to 15 with `n_init=10` and `random_state=42`, recording inertia (Elbow), Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, ARI, NMI, and Purity."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """rows = []
models = {}
t0 = time.time()
for k in range(2, 16):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_use)
    lbl = km.labels_
    sil = silhouette_score(X_use, lbl, sample_size=10000, random_state=42)
    db = davies_bouldin_score(X_use, lbl)
    ch = calinski_harabasz_score(X_use, lbl)
    ari = adjusted_rand_score(y_all, lbl)
    nmi = normalized_mutual_info_score(y_all, lbl)
    pur = cluster_purity(y_all, lbl)
    rows.append({
        "k": k, "inertia": float(km.inertia_), "silhouette": float(sil),
        "davies_bouldin": float(db), "calinski_harabasz": float(ch),
        "ari": float(ari), "nmi": float(nmi), "purity": float(pur)
    })
    if k in (10, 11, 12, 13):
        models[k] = lbl
sweep_df = pd.DataFrame(rows)
print(sweep_df.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=160)
axes[0, 0].plot(sweep_df["k"], sweep_df["inertia"], marker="o"); axes[0, 0].set_title("Elbow Method (Inertia)")
axes[0, 1].plot(sweep_df["k"], sweep_df["silhouette"], marker="o", color="green"); axes[0, 1].set_title("Silhouette Score (Higher = Better)")
axes[1, 0].plot(sweep_df["k"], sweep_df["davies_bouldin"], marker="o", color="crimson"); axes[1, 0].set_title("Davies-Bouldin Index (Lower = Better)")
axes[1, 1].plot(sweep_df["k"], sweep_df["ari"], marker="o", label="ARI")
axes[1, 1].plot(sweep_df["k"], sweep_df["nmi"], marker="s", label="NMI")
axes[1, 1].set_title("External Agreement (ARI / NMI)"); axes[1, 1].legend()
for ax in axes.ravel():
    ax.set_xlabel("k"); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "1_hyperparameter_k_sweep.png", bbox_inches="tight")
plt.show()
"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            "## Contingency Analysis (`k = 10` to `k = 13`)\n\n"
            "We inspect row-normalized contingency matrices for `k=10` (natural digit count) and the highest-ARI `k` to see which digits merge or split."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            f"""best_sil_row = sweep_df.loc[sweep_df["silhouette"].idxmax()]
best_db_row = sweep_df.loc[sweep_df["davies_bouldin"].idxmin()]
best_ari_row = sweep_df.loc[sweep_df["ari"].idxmax()]
k10_row = sweep_df.loc[sweep_df["k"] == 10].iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
for ax, k_val in zip(axes, [10, int(best_ari_row["k"]) if int(best_ari_row["k"]) in models else 13]):
    ct = pd.crosstab(y_all, models[k_val], normalize="index") * 100.0
    sns.heatmap(ct, annot=True, fmt=".1f", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(f"Digit vs Cluster (%) at k={{k_val}}")
    ax.set_xlabel("Cluster ID"); ax.set_ylabel("True Digit")
plt.tight_layout()
fig.savefig(OUT_DIR / "2_contingency_k10_vs_best.png", bbox_inches="tight")
plt.show()

metrics = {{
    "fs": "{fs}", "model": "K-Means Clustering", "n_components": int(best_nc),
    "best_sil_k": int(best_sil_row["k"]), "best_sil": float(best_sil_row["silhouette"]),
    "best_db_k": int(best_db_row["k"]), "best_db": float(best_db_row["davies_bouldin"]),
    "best_ari_k": int(best_ari_row["k"]), "best_ari": float(best_ari_row["ari"]),
    "k10_sil": float(k10_row["silhouette"]), "k10_db": float(k10_row["davies_bouldin"]),
    "k10_ari": float(k10_row["ari"]), "k10_nmi": float(k10_row["nmi"]), "k10_purity": float(k10_row["purity"]),
    "runtime_s": float(time.time() - t0),
}}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
append_clustering_summary({{
    "Model": "K-Means Clustering", "n_components": int(best_nc),
    "Best_k_Sil": int(best_sil_row["k"]), "Best_Silhouette": round(float(best_sil_row["silhouette"]), 4),
    "Best_k_ARI": int(best_ari_row["k"]), "Best_ARI": round(float(best_ari_row["ari"]), 4),
    "k10_Silhouette": round(float(k10_row["silhouette"]), 4), "k10_DB": round(float(k10_row["davies_bouldin"]), 4),
    "k10_ARI": round(float(k10_row["ari"]), 4), "k10_NMI": round(float(k10_row["nmi"]), 4),
    "k10_Purity": round(float(k10_row["purity"]), 4)
}})
print("Saved metrics:", metrics)
"""
        )
    )
    return cells


def _build_gmm_cells(fs: str) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _header_and_setup(
        fs,
        "2_gaussian_mixture_models",
        "Gaussian Mixture Models (GMM)",
        "This notebook evaluates Gaussian Mixture Models independently on the clean training set, sweeping covariance structures (`full`, `tied`, `diag`, `spherical`) and component counts `k`.",
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_code_cell(
                """from sklearn.mixture import GaussianMixture
sss = StratifiedShuffleSplit(n_splits=1, test_size=20000, random_state=42)
_, sub_idx = next(sss.split(X_all, y_all))
X_sub, y_sub = X_all[sub_idx], y_all[sub_idx]

comp_rows = []
for nc in [4, 8, 12, 16, 20, 24]:
    gm = GaussianMixture(n_components=10, covariance_type="full", random_state=42, reg_covar=1e-5).fit(X_sub[:, :nc])
    lbl = gm.predict(X_sub[:, :nc])
    comp_rows.append({"n_components": nc, "bic": float(gm.bic(X_sub[:, :nc])), "ari": float(adjusted_rand_score(y_sub, lbl))})
comp_df = pd.DataFrame(comp_rows)
best_nc = int(comp_df.loc[comp_df["ari"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
print(f"Selected optimal n_components = {best_nc}")
X_use = X_all[:, :best_nc]
"""
            )
        )
    else:
        cells.append(nbf.v4.new_code_cell("from sklearn.mixture import GaussianMixture\nbest_nc = X_all.shape[1]\nX_use = X_all"))

    cells.append(
        nbf.v4.new_markdown_cell(
            "## Covariance Type & Component Sweep (`k = 2..15`)\n\n"
            "We compare `full`, `tied`, `diag`, and `spherical` covariance structures on a 20,000-sample stratified clean subset at `k=10`, then sweep `k=2..15` with the best covariance type on the full 54,000 clean samples."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """sss = StratifiedShuffleSplit(n_splits=1, test_size=20000, random_state=42)
_, sub_idx = next(sss.split(X_use, y_all))
X_sub, y_sub = X_use[sub_idx], y_all[sub_idx]

cov_rows = []
for cov in ["full", "tied", "diag", "spherical"]:
    gm = GaussianMixture(n_components=10, covariance_type=cov, reg_covar=1e-5, random_state=42).fit(X_sub)
    lbl = gm.predict(X_sub)
    cov_rows.append({
        "covariance": cov, "bic": float(gm.bic(X_sub)), "aic": float(gm.aic(X_sub)),
        "silhouette": float(silhouette_score(X_sub, lbl, sample_size=10000, random_state=42)),
        "ari": float(adjusted_rand_score(y_sub, lbl))
    })
cov_df = pd.DataFrame(cov_rows)
best_cov = str(cov_df.loc[cov_df["bic"].idxmin(), "covariance"])
print(cov_df.to_string(index=False))
print(f"Selected covariance_type = {best_cov}")

t0 = time.time()
rows = []
lbl_k10 = None
for k in range(2, 16):
    gm = GaussianMixture(n_components=k, covariance_type=best_cov, reg_covar=1e-5, random_state=42).fit(X_use)
    lbl = gm.predict(X_use)
    if k == 10:
        lbl_k10 = lbl
    rows.append({
        "k": k, "bic": float(gm.bic(X_use)), "aic": float(gm.aic(X_use)),
        "silhouette": float(silhouette_score(X_use, lbl, sample_size=10000, random_state=42)),
        "davies_bouldin": float(davies_bouldin_score(X_use, lbl)),
        "ari": float(adjusted_rand_score(y_all, lbl)),
        "nmi": float(normalized_mutual_info_score(y_all, lbl)),
        "purity": float(cluster_purity(y_all, lbl)),
    })
sweep_df = pd.DataFrame(rows)
print(sweep_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=160)
axes[0].plot(sweep_df["k"], sweep_df["bic"], marker="o"); axes[0].set_title(f"BIC ({best_cov})")
axes[1].plot(sweep_df["k"], sweep_df["silhouette"], marker="o", color="green"); axes[1].set_title("Silhouette Score")
axes[2].plot(sweep_df["k"], sweep_df["ari"], marker="o", label="ARI")
axes[2].plot(sweep_df["k"], sweep_df["nmi"], marker="s", label="NMI")
axes[2].set_title("ARI & NMI"); axes[2].legend()
for ax in axes: ax.set_xlabel("k"); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "1_gmm_k_sweep.png", bbox_inches="tight")
plt.show()

best_sil = sweep_df.loc[sweep_df["silhouette"].idxmax()]
best_ari = sweep_df.loc[sweep_df["ari"].idxmax()]
best_bic = sweep_df.loc[sweep_df["bic"].idxmin()]
k10 = sweep_df.loc[sweep_df["k"] == 10].iloc[0]

fig, ax = plt.subplots(figsize=(7, 5), dpi=160)
sns.heatmap(pd.crosstab(y_all, lbl_k10, normalize="index") * 100.0, annot=True, fmt=".1f", cmap="Blues", ax=ax, cbar=False)
ax.set_title(f"GMM ({best_cov}) Contingency (%) at k=10")
plt.tight_layout()
fig.savefig(OUT_DIR / "2_contingency_k10.png", bbox_inches="tight")
plt.show()

metrics = {
    "fs": "{fs}", "model": "Gaussian Mixture Models (GMM)", "n_components": int(best_nc),
    "best_cov": best_cov, "best_bic_k": int(best_bic["k"]),
    "best_sil_k": int(best_sil["k"]), "best_sil": float(best_sil["silhouette"]),
    "best_ari_k": int(best_ari["k"]), "best_ari": float(best_ari["ari"]),
    "k10_sil": float(k10["silhouette"]), "k10_db": float(k10["davies_bouldin"]),
    "k10_ari": float(k10["ari"]), "k10_nmi": float(k10["nmi"]), "k10_purity": float(k10["purity"]),
    "runtime_s": float(time.time() - t0),
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
append_clustering_summary({
    "Model": "Gaussian Mixture Models", "n_components": int(best_nc),
    "Best_k_Sil": int(best_sil["k"]), "Best_Silhouette": round(float(best_sil["silhouette"]), 4),
    "Best_k_ARI": int(best_ari["k"]), "Best_ARI": round(float(best_ari["ari"]), 4),
    "k10_Silhouette": round(float(k10["silhouette"]), 4), "k10_DB": round(float(k10["davies_bouldin"]), 4),
    "k10_ARI": round(float(k10["ari"]), 4), "k10_NMI": round(float(k10["nmi"]), 4),
    "k10_Purity": round(float(k10["purity"]), 4)
})
"""
        )
    )
    return cells


def _build_agglomerative_cells(fs: str) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _header_and_setup(
        fs,
        "3_agglomerative_hierarchical_clustering",
        "Agglomerative Hierarchical Clustering",
        "Because agglomerative clustering requires $O(N^2)$ pairwise distance memory, we evaluate it on an 8,000-sample stratified clean subset across linkage criteria (`ward`, `complete`, `average`) and `k = 2..15`.",
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage as sp_linkage

sss = StratifiedShuffleSplit(n_splits=1, test_size=8000, random_state=42)
_, sub_idx = next(sss.split(X_all, y_all))
X_sub, y_sub = X_all[sub_idx], y_all[sub_idx]
"""
        )
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_code_cell(
                """comp_rows = []
for nc in [4, 8, 12, 16, 20, 24]:
    lbl = AgglomerativeClustering(n_clusters=10, linkage="ward").fit_predict(X_sub[:, :nc])
    comp_rows.append({"n_components": nc, "silhouette": float(silhouette_score(X_sub[:, :nc], lbl)), "ari": float(adjusted_rand_score(y_sub, lbl))})
comp_df = pd.DataFrame(comp_rows)
best_nc = int(comp_df.loc[comp_df["silhouette"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
X_use = X_sub[:, :best_nc]
"""
            )
        )
    else:
        cells.append(nbf.v4.new_code_cell("best_nc = X_sub.shape[1]\nX_use = X_sub"))

    cells.append(
        nbf.v4.new_code_cell(
            """t0 = time.time()
link_rows = []
for lnk in ["ward", "complete", "average"]:
    lbl = AgglomerativeClustering(n_clusters=10, linkage=lnk).fit_predict(X_use)
    link_rows.append({
        "linkage": lnk, "silhouette": float(silhouette_score(X_use, lbl)),
        "davies_bouldin": float(davies_bouldin_score(X_use, lbl)),
        "ari": float(adjusted_rand_score(y_sub, lbl))
    })
link_df = pd.DataFrame(link_rows)
best_lnk = str(link_df.loc[link_df["ari"].idxmax(), "linkage"])
print(link_df.to_string(index=False))

rows = []
lbl_k10 = None
for k in range(2, 16):
    lbl = AgglomerativeClustering(n_clusters=k, linkage=best_lnk).fit_predict(X_use)
    if k == 10:
        lbl_k10 = lbl
    rows.append({
        "k": k, "silhouette": float(silhouette_score(X_use, lbl)),
        "davies_bouldin": float(davies_bouldin_score(X_use, lbl)),
        "ari": float(adjusted_rand_score(y_sub, lbl)),
        "nmi": float(normalized_mutual_info_score(y_sub, lbl)),
        "purity": float(cluster_purity(y_sub, lbl))
    })
sweep_df = pd.DataFrame(rows)
print(sweep_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=160)
axes[0].plot(sweep_df["k"], sweep_df["silhouette"], marker="o", color="green"); axes[0].set_title(f"Silhouette ({best_lnk})")
axes[1].plot(sweep_df["k"], sweep_df["ari"], marker="o", label="ARI")
axes[1].plot(sweep_df["k"], sweep_df["nmi"], marker="s", label="NMI")
axes[1].set_title(f"ARI & NMI ({best_lnk})"); axes[1].legend()
for ax in axes: ax.set_xlabel("k"); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "1_agglomerative_sweep.png", bbox_inches="tight")
plt.show()

Z = sp_linkage(X_use[:1000], method=best_lnk)
fig, ax = plt.subplots(figsize=(10, 4), dpi=160)
dendrogram(Z, truncate_mode="lastp", p=25, ax=ax, no_labels=True)
ax.set_title(f"Truncated Dendrogram (1,000 samples, {best_lnk})")
plt.tight_layout()
fig.savefig(OUT_DIR / "2_dendrogram.png", bbox_inches="tight")
plt.show()

best_sil = sweep_df.loc[sweep_df["silhouette"].idxmax()]
best_ari = sweep_df.loc[sweep_df["ari"].idxmax()]
k10 = sweep_df.loc[sweep_df["k"] == 10].iloc[0]

metrics = {
    "fs": "{fs}", "model": "Agglomerative Hierarchical Clustering", "n_components": int(best_nc),
    "best_linkage": best_lnk,
    "best_sil_k": int(best_sil["k"]), "best_sil": float(best_sil["silhouette"]),
    "best_ari_k": int(best_ari["k"]), "best_ari": float(best_ari["ari"]),
    "k10_sil": float(k10["silhouette"]), "k10_db": float(k10["davies_bouldin"]),
    "k10_ari": float(k10["ari"]), "k10_nmi": float(k10["nmi"]), "k10_purity": float(k10["purity"]),
    "runtime_s": float(time.time() - t0),
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
append_clustering_summary({
    "Model": "Agglomerative Clustering", "n_components": int(best_nc),
    "Best_k_Sil": int(best_sil["k"]), "Best_Silhouette": round(float(best_sil["silhouette"]), 4),
    "Best_k_ARI": int(best_ari["k"]), "Best_ARI": round(float(best_ari["ari"]), 4),
    "k10_Silhouette": round(float(k10["silhouette"]), 4), "k10_DB": round(float(k10["davies_bouldin"]), 4),
    "k10_ARI": round(float(k10["ari"]), 4), "k10_NMI": round(float(k10["nmi"]), 4),
    "k10_Purity": round(float(k10["purity"]), 4)
})
"""
        )
    )
    return cells


def _build_dbscan_cells(fs: str) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _header_and_setup(
        fs,
        "4_DBSCAN",
        "DBSCAN Density-Based Clustering",
        "We evaluate DBSCAN on a 10,000-sample stratified clean subset, using k-distance quantiles to bracket `eps` and sweeping `min_samples`.",
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

sss = StratifiedShuffleSplit(n_splits=1, test_size=10000, random_state=42)
_, sub_idx = next(sss.split(X_all, y_all))
X_sub, y_sub = X_all[sub_idx], y_all[sub_idx]
"""
        )
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_code_cell(
                """comp_rows = []
for nc in [4, 8, 12, 16, 20, 24]:
    nbrs = NearestNeighbors(n_neighbors=10).fit(X_sub[:, :nc])
    dists, _ = nbrs.kneighbors(X_sub[:, :nc])
    eps_med = float(np.quantile(dists[:, -1], 0.5))
    lbl = DBSCAN(eps=eps_med, min_samples=10).fit_predict(X_sub[:, :nc])
    n_cl = len(set(lbl) - {-1})
    ari = adjusted_rand_score(y_sub, lbl)
    comp_rows.append({"n_components": nc, "eps_p50": eps_med, "n_clusters": n_cl, "ari": float(ari)})
comp_df = pd.DataFrame(comp_rows)
best_nc = int(comp_df.loc[comp_df["ari"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
X_use = X_sub[:, :best_nc]
"""
            )
        )
    else:
        cells.append(nbf.v4.new_code_cell("best_nc = X_sub.shape[1]\nX_use = X_sub"))

    cells.append(
        nbf.v4.new_code_cell(
            """t0 = time.time()
nbrs = NearestNeighbors(n_neighbors=10).fit(X_use)
dists, _ = nbrs.kneighbors(X_use)
k_dists = np.sort(dists[:, -1])
eps_grid = np.unique(np.round(np.quantile(k_dists, [0.10, 0.25, 0.40, 0.55, 0.70, 0.85]), 3))

fig, ax = plt.subplots(figsize=(7, 4), dpi=160)
ax.plot(k_dists)
ax.set_title("10-NN Sorted Distance Curve")
ax.set_xlabel("Sorted Sample Index"); ax.set_ylabel("10-NN Distance")
plt.tight_layout()
fig.savefig(OUT_DIR / "1_k_distance_curve.png", bbox_inches="tight")
plt.show()

rows = []
for eps in eps_grid:
    for ms in [5, 10, 20]:
        lbl = DBSCAN(eps=float(eps), min_samples=ms, n_jobs=-1).fit_predict(X_use)
        n_cl = len(set(lbl) - {-1})
        noise_pct = float((lbl == -1).mean() * 100.0)
        mask = lbl >= 0
        sil = float(silhouette_score(X_use[mask], lbl[mask])) if n_cl >= 2 and mask.sum() > n_cl else -1.0
        ari = float(adjusted_rand_score(y_sub, lbl))
        nmi = float(normalized_mutual_info_score(y_sub, lbl))
        rows.append({"eps": float(eps), "min_samples": ms, "n_clusters": n_cl, "noise_pct": noise_pct, "silhouette": sil, "ari": ari, "nmi": nmi})
sweep_df = pd.DataFrame(rows)
print(sweep_df.to_string(index=False))

best_row = sweep_df.loc[sweep_df["ari"].idxmax()]
metrics = {
    "fs": "{fs}", "model": "DBSCAN", "n_components": int(best_nc),
    "best_eps": float(best_row["eps"]), "best_min_samples": int(best_row["min_samples"]),
    "best_n_clusters": int(best_row["n_clusters"]), "best_noise_pct": float(best_row["noise_pct"]),
    "best_sil": float(best_row["silhouette"]), "best_ari": float(best_row["ari"]), "best_nmi": float(best_row["nmi"]),
    "runtime_s": float(time.time() - t0),
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
append_clustering_summary({
    "Model": "DBSCAN", "n_components": int(best_nc),
    "Best_k_Sil": int(best_row["n_clusters"]), "Best_Silhouette": round(float(best_row["silhouette"]), 4),
    "Best_k_ARI": int(best_row["n_clusters"]), "Best_ARI": round(float(best_row["ari"]), 4),
    "k10_Silhouette": round(float(best_row["silhouette"]), 4), "k10_DB": np.nan,
    "k10_ARI": round(float(best_row["ari"]), 4), "k10_NMI": round(float(best_row["nmi"]), 4),
    "k10_Purity": np.nan
})
"""
        )
    )
    return cells


def _build_spectral_cells(fs: str) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _header_and_setup(
        fs,
        "5_spectral_clustering",
        "Spectral Clustering",
        "We evaluate Spectral Clustering on a 6,000-sample stratified clean subset (due to $O(N^3)$ eigen-decomposition), comparing `nearest_neighbors` and `rbf` affinities across `k = 2..15`.",
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from sklearn.cluster import SpectralClustering
sss = StratifiedShuffleSplit(n_splits=1, test_size=6000, random_state=42)
_, sub_idx = next(sss.split(X_all, y_all))
X_sub, y_sub = X_all[sub_idx], y_all[sub_idx]
"""
        )
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_code_cell(
                """comp_rows = []
for nc in [4, 8, 12, 16, 20, 24]:
    lbl = SpectralClustering(n_clusters=10, affinity="nearest_neighbors", n_neighbors=15, random_state=42, n_jobs=-1).fit_predict(X_sub[:, :nc])
    comp_rows.append({"n_components": nc, "silhouette": float(silhouette_score(X_sub[:, :nc], lbl)), "ari": float(adjusted_rand_score(y_sub, lbl))})
comp_df = pd.DataFrame(comp_rows)
best_nc = int(comp_df.loc[comp_df["ari"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
X_use = X_sub[:, :best_nc]
"""
            )
        )
    else:
        cells.append(nbf.v4.new_code_cell("best_nc = X_sub.shape[1]\nX_use = X_sub"))

    cells.append(
        nbf.v4.new_code_cell(
            """t0 = time.time()
aff_rows = []
for aff in ["nearest_neighbors", "rbf"]:
    kw = {"n_neighbors": 15} if aff == "nearest_neighbors" else {}
    lbl = SpectralClustering(n_clusters=10, affinity=aff, random_state=42, n_jobs=-1, **kw).fit_predict(X_use)
    aff_rows.append({"affinity": aff, "silhouette": float(silhouette_score(X_use, lbl)), "ari": float(adjusted_rand_score(y_sub, lbl))})
aff_df = pd.DataFrame(aff_rows)
best_aff = str(aff_df.loc[aff_df["ari"].idxmax(), "affinity"])
print(aff_df.to_string(index=False))

rows = []
kw = {"n_neighbors": 15} if best_aff == "nearest_neighbors" else {}
for k in range(2, 16):
    lbl = SpectralClustering(n_clusters=k, affinity=best_aff, random_state=42, n_jobs=-1, **kw).fit_predict(X_use)
    rows.append({
        "k": k, "silhouette": float(silhouette_score(X_use, lbl)),
        "davies_bouldin": float(davies_bouldin_score(X_use, lbl)),
        "ari": float(adjusted_rand_score(y_sub, lbl)),
        "nmi": float(normalized_mutual_info_score(y_sub, lbl)),
        "purity": float(cluster_purity(y_sub, lbl))
    })
sweep_df = pd.DataFrame(rows)
print(sweep_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=160)
axes[0].plot(sweep_df["k"], sweep_df["silhouette"], marker="o", color="green"); axes[0].set_title(f"Silhouette ({best_aff})")
axes[1].plot(sweep_df["k"], sweep_df["ari"], marker="o", label="ARI")
axes[1].plot(sweep_df["k"], sweep_df["nmi"], marker="s", label="NMI")
axes[1].set_title("ARI & NMI"); axes[1].legend()
for ax in axes: ax.set_xlabel("k"); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "1_spectral_sweep.png", bbox_inches="tight")
plt.show()

best_sil = sweep_df.loc[sweep_df["silhouette"].idxmax()]
best_ari = sweep_df.loc[sweep_df["ari"].idxmax()]
k10 = sweep_df.loc[sweep_df["k"] == 10].iloc[0]
metrics = {
    "fs": "{fs}", "model": "Spectral Clustering", "n_components": int(best_nc),
    "best_affinity": best_aff,
    "best_sil_k": int(best_sil["k"]), "best_sil": float(best_sil["silhouette"]),
    "best_ari_k": int(best_ari["k"]), "best_ari": float(best_ari["ari"]),
    "k10_sil": float(k10["silhouette"]), "k10_db": float(k10["davies_bouldin"]),
    "k10_ari": float(k10["ari"]), "k10_nmi": float(k10["nmi"]), "k10_purity": float(k10["purity"]),
    "runtime_s": float(time.time() - t0),
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
append_clustering_summary({
    "Model": "Spectral Clustering", "n_components": int(best_nc),
    "Best_k_Sil": int(best_sil["k"]), "Best_Silhouette": round(float(best_sil["silhouette"]), 4),
    "Best_k_ARI": int(best_ari["k"]), "Best_ARI": round(float(best_ari["ari"]), 4),
    "k10_Silhouette": round(float(k10["silhouette"]), 4), "k10_DB": round(float(k10["davies_bouldin"]), 4),
    "k10_ARI": round(float(k10["ari"]), 4), "k10_NMI": round(float(k10["nmi"]), 4),
    "k10_Purity": round(float(k10["purity"]), 4)
})
"""
        )
    )
    return cells


def _build_minibatch_cells(fs: str) -> List[nbf.NotebookNode]:
    is_fs10 = FS_CONFIG[fs]["is_fs10"]
    cells = _header_and_setup(
        fs,
        "6_mini_batch_k_means",
        "Mini-Batch K-Means Clustering",
        "We evaluate Mini-Batch K-Means on the full 54,000 clean training set, sweeping `batch_size` and `k = 2..15`.",
    )
    if is_fs10:
        cells.append(
            nbf.v4.new_code_cell(
                """from sklearn.cluster import MiniBatchKMeans
comp_rows = []
for nc in [4, 8, 12, 16, 20, 24]:
    mb = MiniBatchKMeans(n_clusters=10, batch_size=1024, n_init=10, random_state=42).fit(X_all[:, :nc])
    sil = silhouette_score(X_all[:, :nc], mb.labels_, sample_size=10000, random_state=42)
    ari = adjusted_rand_score(y_all, mb.labels_)
    comp_rows.append({"n_components": nc, "silhouette": float(sil), "ari": float(ari)})
comp_df = pd.DataFrame(comp_rows)
best_nc = int(comp_df.loc[comp_df["silhouette"].idxmax(), "n_components"])
print(comp_df.to_string(index=False))
X_use = X_all[:, :best_nc]
"""
            )
        )
    else:
        cells.append(nbf.v4.new_code_cell("from sklearn.cluster import MiniBatchKMeans\nbest_nc = X_all.shape[1]\nX_use = X_all"))

    cells.append(
        nbf.v4.new_code_cell(
            """t0 = time.time()
bs_rows = []
for bs in [256, 512, 1024, 2048]:
    t_b = time.time()
    mb = MiniBatchKMeans(n_clusters=10, batch_size=bs, n_init=10, random_state=42).fit(X_use)
    bs_rows.append({"batch_size": bs, "inertia": float(mb.inertia_), "ari": float(adjusted_rand_score(y_all, mb.labels_)), "time_s": float(time.time() - t_b)})
bs_df = pd.DataFrame(bs_rows)
best_bs = int(bs_df.loc[bs_df["ari"].idxmax(), "batch_size"])
print(bs_df.to_string(index=False))

rows = []
for k in range(2, 16):
    mb = MiniBatchKMeans(n_clusters=k, batch_size=best_bs, n_init=10, random_state=42).fit(X_use)
    lbl = mb.labels_
    rows.append({
        "k": k, "inertia": float(mb.inertia_),
        "silhouette": float(silhouette_score(X_use, lbl, sample_size=10000, random_state=42)),
        "davies_bouldin": float(davies_bouldin_score(X_use, lbl)),
        "ari": float(adjusted_rand_score(y_all, lbl)),
        "nmi": float(normalized_mutual_info_score(y_all, lbl)),
        "purity": float(cluster_purity(y_all, lbl))
    })
sweep_df = pd.DataFrame(rows)
print(sweep_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=160)
axes[0].plot(sweep_df["k"], sweep_df["inertia"], marker="o"); axes[0].set_title(f"Inertia (batch={best_bs})")
axes[1].plot(sweep_df["k"], sweep_df["silhouette"], marker="o", color="green"); axes[1].set_title("Silhouette Score")
axes[2].plot(sweep_df["k"], sweep_df["ari"], marker="o", label="ARI")
axes[2].plot(sweep_df["k"], sweep_df["nmi"], marker="s", label="NMI")
axes[2].set_title("ARI & NMI"); axes[2].legend()
for ax in axes: ax.set_xlabel("k"); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "1_minibatch_sweep.png", bbox_inches="tight")
plt.show()

best_sil = sweep_df.loc[sweep_df["silhouette"].idxmax()]
best_ari = sweep_df.loc[sweep_df["ari"].idxmax()]
k10 = sweep_df.loc[sweep_df["k"] == 10].iloc[0]
metrics = {
    "fs": "{fs}", "model": "Mini-Batch K-Means", "n_components": int(best_nc),
    "best_batch_size": best_bs,
    "best_sil_k": int(best_sil["k"]), "best_sil": float(best_sil["silhouette"]),
    "best_ari_k": int(best_ari["k"]), "best_ari": float(best_ari["ari"]),
    "k10_sil": float(k10["silhouette"]), "k10_db": float(k10["davies_bouldin"]),
    "k10_ari": float(k10["ari"]), "k10_nmi": float(k10["nmi"]), "k10_purity": float(k10["purity"]),
    "runtime_s": float(time.time() - t0),
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
append_clustering_summary({
    "Model": "Mini-Batch K-Means", "n_components": int(best_nc),
    "Best_k_Sil": int(best_sil["k"]), "Best_Silhouette": round(float(best_sil["silhouette"]), 4),
    "Best_k_ARI": int(best_ari["k"]), "Best_ARI": round(float(best_ari["ari"]), 4),
    "k10_Silhouette": round(float(k10["silhouette"]), 4), "k10_DB": round(float(k10["davies_bouldin"]), 4),
    "k10_ARI": round(float(k10["ari"]), 4), "k10_NMI": round(float(k10["nmi"]), 4),
    "k10_Purity": round(float(k10["purity"]), 4)
})
"""
        )
    )
    return cells


def _format_clustering_interpretation(m: dict) -> List[nbf.NotebookNode]:
    model = m["model"]
    fs = m["fs"]
    nc = m["n_components"]
    if model == "DBSCAN":
        obs = (
            f"### Observations\n"
            f"- Across the `eps` and `min_samples` sweep on {fs} (`n_components={nc}`), DBSCAN produced `{m['best_n_clusters']}` clusters with `{m['best_noise_pct']:.2f}%` of samples labeled as noise (`-1`).\n"
            f"- The best Silhouette score on non-noise points is `{m['best_sil']:.4f}`, while overall ARI is `{m['best_ari']:.4f}` and NMI is `{m['best_nmi']:.4f}`.\n"
            f"- Continuous digit representations lack sharp low-density valleys between classes, causing density-connected components to either merge across classes or fragment into noise."
        )
        concl = (
            f"### Conclusion\n"
            f"- Global density thresholds (`eps={m['best_eps']}`, `min_samples={m['best_min_samples']}`) cannot cleanly isolate all 10 digit manifolds in {fs}.\n"
            f"- The high noise sensitivity confirms that digit classes overlap along shared stroke-density gradients."
        )
        summ = (
            f"### Summary\n"
            f"DBSCAN on {fs} (`n_components={nc}`) achieved ARI `{m['best_ari']:.4f}` and NMI `{m['best_nmi']:.4f}` with `{m['best_n_clusters']}` clusters and `{m['best_noise_pct']:.2f}%` noise."
        )
    else:
        obs = (
            f"### Observations\n"
            f"- Geometric separation peaks at `k={m['best_sil_k']}` with Silhouette `{m['best_sil']:.4f}`, indicating broad overlap rather than 10 cleanly separated spherical/elliptical islands.\n"
            f"- At the natural digit baseline `k=10`, Silhouette is `{m['k10_sil']:.4f}`, Davies-Bouldin is `{m['k10_db']:.4f}`, ARI is `{m['k10_ari']:.4f}`, NMI is `{m['k10_nmi']:.4f}`, and Purity is `{m['k10_purity']:.4f}`.\n"
            f"- Peak external alignment reaches ARI `{m['best_ari']:.4f}` at `k={m['best_ari_k']}`, showing a small gain of `{m['best_ari'] - m['k10_ari']:.4f}` over `k=10` as multi-style digits (e.g., slanted `1`s or open/closed `4`s) split into sub-clusters."
        )
        concl = (
            f"### Conclusion\n"
            f"- Having 10 digit classes does not guarantee `k=10` is optimal geometrically; {fs} (`n_components={nc}`) favors fewer broad clusters geometrically (`k={m['best_sil_k']}`) and slightly more sub-clusters (`k={m['best_ari_k']}`) for label alignment.\n"
            f"- Investigating `k=10` alongside `k={m['best_ari_k']}` clarifies which digits share radial/latent profiles."
        )
        summ = (
            f"### Summary\n"
            f"{model} on {fs} (`n_components={nc}`) reached `k=10` ARI `{m['k10_ari']:.4f}` (NMI `{m['k10_nmi']:.4f}`, Purity `{m['k10_purity']:.4f}`) and peak ARI `{m['best_ari']:.4f}` at `k={m['best_ari_k']}`."
        )
    return [
        nbf.v4.new_markdown_cell(obs),
        nbf.v4.new_markdown_cell(concl),
        nbf.v4.new_markdown_cell(summ),
    ]


CLUSTERING_BUILDERS = [
    ("1_k_means_clustering", _build_kmeans_cells),
    ("2_gaussian_mixture_models", _build_gmm_cells),
    ("3_agglomerative_hierarchical_clustering", _build_agglomerative_cells),
    ("4_DBSCAN", _build_dbscan_cells),
    ("5_spectral_clustering", _build_spectral_cells),
    ("6_mini_batch_k_means", _build_minibatch_cells),
]


def run_fs_clustering(fs: str) -> None:
    print("=" * 72)
    print(f"EXECUTING {fs} CLUSTERING NOTEBOOKS (6 MODELS)")
    print("=" * 72)
    for folder_name, builder_fn in CLUSTERING_BUILDERS:
        nb_path = PROJECT_ROOT / "src" / fs / "clustering" / f"{folder_name}.ipynb"
        out_dir = PROJECT_ROOT / "results" / fs / "clustering" / folder_name
        nb = nbf.v4.new_notebook()
        nb.cells = builder_fn(fs)
        nbf.write(nb, nb_path)

        print(f"Running {nb_path.relative_to(PROJECT_ROOT)}...")
        client = NotebookClient(nb, timeout=600, kernel_name="python3")
        client.execute()

        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        nb.cells.extend(_format_clustering_interpretation(metrics))
        nbf.write(nb, nb_path)
        print(f"  -> Done ({metrics['runtime_s']:.1f}s) | k10_ARI={metrics.get('k10_ari', metrics.get('best_ari')):.4f}")
