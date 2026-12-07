"""Part B on A3: unsupervised clustering of the 14 ring-mean features.

Labels are NEVER used to fit any clustering model. They are used only afterwards, to evaluate/interpret.
Data: the 54,000 ORIGINAL (non-augmented) training rows, standardised with the saved A3 scaler,
then a fixed random subsample of --n rows (same rows for every method, so comparisons are fair).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score, homogeneity_completeness_v_measure)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
SEED = 42


# ------------------------------------------------------------------ data
class Data:
    def __init__(self, n, train_csv):
        D = np.load(ROOT / "data/features/A3_features.npz")
        orig = ~D["is_aug"]
        X, y, tr_idx = D["S_train_aug"][orig], D["y_train_aug"][orig], D["train_idx"]
        assert len(X) == len(tr_idx)
        rng = np.random.default_rng(SEED)
        self.sub = np.sort(rng.choice(len(X), min(n, len(X)), replace=False))
        self.X, self.y = X[self.sub], y[self.sub]            # y is used ONLY for evaluation
        self.rows = tr_idx[self.sub]                         # row numbers in the original 60k training file
        self.raw = None
        csv = train_csv or ROOT / "data/raw/mnist_train.csv"
        if Path(csv).exists():
            from data_loading import load_csv
            self.raw = load_csv(csv)[0][self.rows]          # (n,28,28) uint8 images of the same rows
        else:
            print("note: mnist_train.csv not found -> image-based outputs and raw-pixel reference are skipped")


# ------------------------------------------------------------------ metrics
def internal(X, lab, seed=0):
    m = lab != -1; out = {"n_clusters": int(len(np.unique(lab[m]))), "n_noise": int((~m).sum())}
    keys = ["silhouette", "davies_bouldin", "calinski_harabasz", "wcss"]
    if out["n_clusters"] < 2: return {**out, **{k: np.nan for k in keys}}
    Xm, lm = X[m], lab[m]
    out["silhouette"] = silhouette_score(Xm, lm, sample_size=min(5000, len(lm)), random_state=seed)
    out["davies_bouldin"] = davies_bouldin_score(Xm, lm)
    out["calinski_harabasz"] = calinski_harabasz_score(Xm, lm)
    out["wcss"] = float(sum(((Xm[lm == c] - Xm[lm == c].mean(0)) ** 2).sum() for c in np.unique(lm)))
    return out


def external(y, lab):
    """Noise points (-1) count as one extra group here."""
    h, c, v = homogeneity_completeness_v_measure(y, lab)
    return {"ARI": adjusted_rand_score(y, lab), "NMI": normalized_mutual_info_score(y, lab),
            "homogeneity": h, "completeness": c, "v_measure": v}


def fit_predict(name, X, k, seed=SEED, **kw):
    if name == "KMeans": return KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    if name == "MiniBatchKMeans": return MiniBatchKMeans(k, n_init=10, batch_size=1024, random_state=seed).fit_predict(X)
    if name == "GMM": return GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(X).predict(X)
    if name == "Agglomerative": return AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    if name == "Spectral":
        return SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=15, random_state=seed).fit_predict(X)
    if name == "DBSCAN": return DBSCAN(eps=kw["eps"], min_samples=kw.get("min_samples", 15)).fit_predict(X)
    raise ValueError(name)


def evaluate(name, X, y, k=None, **kw):
    t = time.perf_counter(); lab = fit_predict(name, X, k, **kw); t = time.perf_counter() - t
    return lab, {"method": name, "fit_time_s": t, **internal(X, lab), **external(y, lab)}


# ------------------------------------------------------------------ 1. choosing k
def choose_k(d, ks=range(2, 16)):
    rows = []
    for k in ks:
        km = KMeans(k, n_init=5, random_state=SEED).fit(d.X); lab = km.labels_
        bic = GaussianMixture(k, covariance_type="full", random_state=SEED).fit(d.X).bic(d.X)
        rows.append({"k": k, "wcss": km.inertia_, **{m: internal(d.X, lab)[m] for m in ("silhouette", "davies_bouldin", "calinski_harabasz")},
                     "gmm_bic": bic, "ARI": adjusted_rand_score(d.y, lab), "NMI": normalized_mutual_info_score(d.y, lab)})
        print({a: round(b, 4) for a, b in rows[-1].items()}, flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / "clustering_k_selection_A3.csv", index=False)
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
    for a, (c, t) in zip(ax.ravel(), [("wcss", "WCSS (elbow, lower=tighter)"), ("silhouette", "Silhouette (higher=better)"),
            ("davies_bouldin", "Davies-Bouldin (lower=better)"), ("calinski_harabasz", "Calinski-Harabasz (higher=better)"),
            ("gmm_bic", "GMM BIC (lower=better)"), (None, "External: ARI / NMI (labels used only to evaluate)")]):
        if c: a.plot(df.k, df[c], "o-")
        else: a.plot(df.k, df.ARI, "o-", label="ARI"); a.plot(df.k, df.NMI, "s-", label="NMI"); a.legend()
        a.axvline(10, color="grey", ls=":"); a.set_title(t, fontsize=9); a.set_xlabel("k")
    fig.suptitle("Choosing the number of clusters, A3 features (dotted line = 10 digits)"); fig.tight_layout()
    fig.savefig(RES / "clustering_k_selection_A3.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ 2. method comparison at k
def compare_methods(d, k):
    rows, labs = [], {}
    for name in ("KMeans", "MiniBatchKMeans", "GMM", "Agglomerative", "Spectral"):
        labs[name], r = evaluate(name, d.X, d.y, k); r["setting"] = f"k={k}"; rows.append(r)
        print(name, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items() if a != "method"}, flush=True)
    # DBSCAN: eps taken from quantiles of the 15-NN distance (scale free); every setting is reported, none forced to k clusters
    kd = NearestNeighbors(n_neighbors=15).fit(d.X).kneighbors(d.X)[0][:, -1]
    for q in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        eps = float(np.quantile(kd, q)); lab, r = evaluate("DBSCAN", d.X, d.y, eps=eps, min_samples=15)
        r["setting"] = f"eps={eps:.3f} (q{int(q*100)}), min_samples=15"; r["noise_fraction"] = r["n_noise"] / len(d.y)
        rows.append(r); labs[f"DBSCAN_q{int(q*100)}"] = lab
        print("DBSCAN", r["setting"], "clusters", r["n_clusters"], "noise", r["n_noise"], "ARI", round(r["ARI"], 4), flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / "clustering_methods_A3.csv", index=False)
    np.savez(RES / "cluster_labels_A3.npz", sub=d.sub, y=d.y, **labs)
    return labs


# ------------------------------------------------------------------ 3. repeated runs (stochastic methods)
def repeats(d, k, seeds):
    rows = []
    for name in ("KMeans", "MiniBatchKMeans", "GMM"):
        for s in range(seeds):
            lab, r = evaluate(name, d.X, d.y, k, seed=SEED + s); r["seed"] = SEED + s; rows.append(r)
    raw = pd.DataFrame(rows)
    sm = raw.groupby("method").agg(**{f"{c}_{f}": (c, f) for c in ("ARI", "NMI", "silhouette") for f in ("mean", "std")}).reset_index()
    raw.to_csv(RES / "clustering_repeats_raw_A3.csv", index=False); sm.to_csv(RES / "clustering_repeats_summary_A3.csv", index=False)
    print(sm.round(4).to_string(index=False))


# ------------------------------------------------------------------ 4. feature representation
def representation(d, k):
    rows = []
    def add(name, Z):
        lab, r = evaluate("KMeans", Z, d.y, k); r.update(representation=name, space_dim=Z.shape[1]); rows.append(r)
        print(name, {a: round(r[a], 4) for a in ("ARI", "NMI", "v_measure")}, flush=True)
    add("A3 ring means (14-D, standardised)", d.X)
    for nc in (2, 3, 5, 8): add(f"A3 -> PCA {nc}", PCA(nc, random_state=SEED).fit_transform(d.X))
    if d.raw is not None:
        Xr = d.raw.reshape(len(d.raw), 784).astype(np.float32) / 255
        add("reference: raw 784 pixels", Xr)
        add("reference: raw pixels -> PCA 50", PCA(50, random_state=SEED).fit_transform(Xr))
    df = pd.DataFrame(rows)[["representation", "space_dim", "ARI", "NMI", "homogeneity", "completeness", "v_measure",
                             "silhouette", "davies_bouldin", "calinski_harabasz", "fit_time_s"]]
    df.to_csv(RES / "clustering_representations_A3.csv", index=False)
    print("note: internal scores are NOT comparable across different spaces; compare the external ones.")


# ------------------------------------------------------------------ 5. visualisation + interpretation
def visualise(d, k, tsne_n, do_umap=True):
    lab = fit_predict("KMeans", d.X, k)
    ct = pd.crosstab(lab, d.y).reindex(columns=range(10), fill_value=0)
    purity = ct.max(1) / ct.sum(1); major = ct.idxmax(1)
    tab = pd.DataFrame({"size": ct.sum(1), "majority_digit": major, "purity": purity.round(3)}); tab.to_csv(RES / "clustering_kmeans_cluster_summary_A3.csv")
    ct.to_csv(RES / "clustering_kmeans_contingency_A3.csv")
    share = (ct.max(0) / ct.sum(0)); share.to_csv(RES / "clustering_digit_best_cluster_share_A3.csv", header=["share_in_best_cluster"])
    print(tab.to_string()); print("overall purity:", round(ct.max(1).sum() / ct.values.sum(), 4))
    print("share of each digit in its single best cluster:", share.round(2).to_dict())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].bar(ct.index, ct.sum(1)); ax[0].set_xlabel("cluster"); ax[0].set_ylabel("images"); ax[0].set_title("K-means cluster sizes")
    im = ax[1].imshow(ct.values, cmap="Blues"); plt.colorbar(im, ax=ax[1]); ax[1].set_xlabel("true digit"); ax[1].set_ylabel("cluster")
    ax[1].set_xticks(range(10)); ax[1].set_yticks(range(len(ct))); ax[1].set_title("Cluster vs true digit (counts)")
    for i in range(ct.shape[0]):
        for j in range(10): ax[1].text(j, i, ct.values[i, j], ha="center", va="center", fontsize=6, color="white" if ct.values[i, j] > ct.values.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(RES / "clustering_sizes_contingency_A3.png", dpi=150); plt.close(fig)

    m = min(tsne_n, len(d.y)); Z = d.X[:m]; L = lab[:m]; Y = d.y[:m]
    embeds = {"PCA (2 components)": PCA(2, random_state=SEED).fit_transform(Z),
              "t-SNE": TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(Z)}
    if do_umap:
        try:
            import umap; embeds["UMAP"] = umap.UMAP(random_state=SEED).fit_transform(Z)
        except Exception as e: print("UMAP skipped:", type(e).__name__, "(pip install umap-learn)")
    fig, ax = plt.subplots(2, len(embeds), figsize=(4.6 * len(embeds), 8.6), squeeze=False)
    for j, (nm, E) in enumerate(embeds.items()):
        ax[0, j].scatter(E[:, 0], E[:, 1], c=L, cmap="tab10", s=3); ax[0, j].set_title(f"{nm}: coloured by K-means cluster")
        ax[1, j].scatter(E[:, 0], E[:, 1], c=Y, cmap="tab10", s=3); ax[1, j].set_title(f"{nm}: coloured by TRUE digit")
        for a in ax[:, j]: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"2-D views of the 14-D A3 space ({m} points). Projections distort distances; read with care.", fontsize=10)
    fig.tight_layout(); fig.savefig(RES / "clustering_projections_A3.png", dpi=140); plt.close(fig)

    if d.raw is None: return
    n_near, n_rand = 6, 6; rng = np.random.default_rng(0)
    fig, ax = plt.subplots(k, n_near + n_rand, figsize=(1.0 * (n_near + n_rand), 1.05 * k))
    for c in range(k):
        mem = np.where(lab == c)[0]; cen = d.X[mem].mean(0)
        near = mem[np.argsort(((d.X[mem] - cen) ** 2).sum(1))[:n_near]]; rnd = rng.choice(mem, min(n_rand, len(mem)), replace=False)
        for j in range(n_near + n_rand):
            ax[c, j].axis("off"); idx = near[j] if j < n_near and j < len(near) else (rnd[j - n_near] if j >= n_near and j - n_near < len(rnd) else None)
            if idx is not None: ax[c, j].imshow(d.raw[idx], cmap="gray")
        ax[c, 0].set_title(f"cluster {c}: n={len(mem)}, majority {major[c]} ({purity[c]:.0%})", loc="left", fontsize=7)
    fig.suptitle("Left 6: closest to the cluster centre. Right 6: random members.", fontsize=9, y=1.0)
    fig.tight_layout(); fig.savefig(RES / "clustering_cluster_images_A3.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------ 6. relation to supervised results
def vs_supervised(d, k):
    f = RES / "per_digit_metrics_A3.csv"
    if not f.exists(): print("skipped: run run_extras.py per_digit first (needs per_digit_metrics_A3.csv)"); return
    from scipy.stats import spearmanr
    ct = pd.crosstab(fit_predict("KMeans", d.X, k), d.y).reindex(columns=range(10), fill_value=0)
    share = ct.max(0) / ct.sum(0); f1 = pd.read_csv(f).groupby("digit")["f1"].mean()
    out = pd.DataFrame({"mean_classifier_f1": f1, "kmeans_best_cluster_share": share.values}); out.to_csv(RES / "clustering_vs_classification_A3.csv")
    rho, p = spearmanr(out.mean_classifier_f1, out.kmeans_best_cluster_share)
    print(out.round(3).to_string()); print(f"Spearman rho={rho:.3f} (p={p:.3f}, only 10 digits, so treat as descriptive)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000, help="rows used for every method")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--tsne-n", type=int, default=5000)
    p.add_argument("--train-csv", type=Path, default=None)
    p.add_argument("--sections", nargs="*", default=["choose_k", "methods", "repeats", "representation", "visualise", "supervised"])
    a = p.parse_args(); RES.mkdir(exist_ok=True); d = Data(a.n, a.train_csv)
    print(f"clustering {len(d.y)} original training rows, 14-D A3 features (labels held back for evaluation)")
    for s in a.sections:
        t = time.perf_counter(); print(f"\n===== {s} =====", flush=True)
        {"choose_k": lambda: choose_k(d), "methods": lambda: compare_methods(d, a.k), "repeats": lambda: repeats(d, a.k, a.seeds),
         "representation": lambda: representation(d, a.k), "visualise": lambda: visualise(d, a.k, a.tsne_n),
         "supervised": lambda: vs_supervised(d, a.k)}[s]()
        print(f"({s}: {time.perf_counter() - t:.0f}s)")
