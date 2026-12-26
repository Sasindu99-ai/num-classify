"""Compile unified report_metrics.json and generate 6 cross-FS synthesis figures (300 DPI).

Reads verified results across FS1–FS10 from `results/FS*/tables/` and
`results/master_tables/`, outputs:
  - `results/master_tables/report_metrics.json`
  - `results/master_tables/figures/fig01_pipeline_architecture.png`
  - `results/master_tables/figures/fig02_raw_vs_contour_ablation.png`
  - `results/master_tables/figures/fig03_dim_vs_accuracy_pareto.png`
  - `results/master_tables/figures/fig04_cross_fs_clustering.png`
  - `results/master_tables/figures/fig05_model_family_heatmap.png`
  - `results/master_tables/figures/fig06_accuracy_vs_cost.png`
"""

from pathlib import Path
import json
import glob
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "master_tables"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent academic palette
NAVY = "#1F3A5F"
TEAL = "#1B998B"
AMBER = "#D97706"
CORAL = "#DC2626"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

FS_META = {
    "FS1": {
        "short_name": "Raw 784 Pixels",
        "path_type": "Raw Grayscale",
        "phase": "Phase 1",
        "dim": 784,
        "owner": "R. Thilac (E/22/395)",
        "legacy": "A1",
        "augmentation": "None (clean 54k train)",
        "description": "Full 28×28 normalized grayscale pixel intensities flattened to 784D.",
    },
    "FS2": {
        "short_name": "Raw Row+Col Sums",
        "path_type": "Raw Grayscale",
        "phase": "Phase 1",
        "dim": 56,
        "owner": "L.R.Y. Perera (E/22/282)",
        "legacy": "A2",
        "augmentation": "3× affine aug (162k train)",
        "description": "28 horizontal row sums + 28 vertical column sums of [0,1] grayscale pixels (+ 2D Raw CNN baseline on unreduced 28×28 images).",
    },
    "FS3": {
        "short_name": "Raw 14 Ring Means",
        "path_type": "Raw Grayscale",
        "phase": "Phase 1",
        "dim": 14,
        "owner": "P.M.A. Senevirathna (E/22/370)",
        "legacy": "A3",
        "augmentation": "3× affine aug (162k train)",
        "description": "Mean grayscale intensity within 14 concentric square rings from border (r=0) to center 2×2 block (r=13).",
    },
    "FS4": {
        "short_name": "Contour 784 Pixels",
        "path_type": "1 px Contour",
        "phase": "Phase 1",
        "dim": 784,
        "owner": "Y.D.S. Perera (E/22/285)",
        "legacy": "B1",
        "augmentation": "None (clean 54k train)",
        "description": "Flattened 28×28 binary 1 px contours (threshold 100, 3×3 MinFilter erosion, subtract) (+ 2D Contour CNN baseline).",
    },
    "FS5": {
        "short_name": "Contour Row+Col Sums",
        "path_type": "1 px Contour",
        "phase": "Phase 1",
        "dim": 56,
        "owner": "W.D.M.G.D.C. Wijewardhane (E/22/446)",
        "legacy": "B2",
        "augmentation": "3× affine aug (162k train)",
        "description": "28 row edge-pixel counts + 28 column edge-pixel counts computed from 1 px binary contour images.",
    },
    "FS6": {
        "short_name": "Contour 14 Ring Means",
        "path_type": "1 px Contour",
        "phase": "Phase 1",
        "dim": 14,
        "owner": "P.M.S.S. Wijethunga (E/22/445)",
        "legacy": "B3",
        "augmentation": "3× affine aug (162k train)",
        "description": "Mean 1 px binary edge density across 14 concentric square rings.",
    },
    "FS7": {
        "short_name": "Raw H-Half Rings",
        "path_type": "Raw Grayscale",
        "phase": "Phase 2",
        "dim": 28,
        "owner": "All Team Members (Collaborative)",
        "legacy": "—",
        "augmentation": "Clean vs. 3× aug ablation per model",
        "description": "14 concentric rings partitioned horizontally into Top (r<14) and Bottom (r≥14) halves (28D).",
    },
    "FS8": {
        "short_name": "Raw V-Half Rings",
        "path_type": "Raw Grayscale",
        "phase": "Phase 2",
        "dim": 28,
        "owner": "All Team Members (Collaborative)",
        "legacy": "—",
        "augmentation": "Clean vs. 3× aug ablation per model",
        "description": "14 concentric rings partitioned vertically into Left (c<14) and Right (c≥14) halves (28D).",
    },
    "FS9": {
        "short_name": "Raw Quadrant Rings",
        "path_type": "Raw Grayscale",
        "phase": "Phase 2",
        "dim": 56,
        "owner": "All Team Members (Collaborative)",
        "legacy": "—",
        "augmentation": "Clean vs. 3× aug ablation per model",
        "description": "14 concentric rings partitioned into four quadrants: TL, TR, BL, and BR (4 × 14 = 56D).",
    },
    "FS10": {
        "short_name": "Deep AE + PCA Latent",
        "path_type": "Raw Grayscale",
        "phase": "Phase 2",
        "dim": 24,
        "owner": "All Team Members (Collaborative)",
        "legacy": "—",
        "augmentation": "AE on clean 54k; clean vs. aug downstream",
        "description": "Symmetric PyTorch autoencoder (784→512→128→24→128→512→784) + orthogonal PCA rotation in 24D latent space.",
    },
}

MODEL_FAMILIES = [
    "Logistic Regression",
    "LDA",
    "Naive Bayes",
    "Decision Tree",
    "Random Forest",
    "k-NN",
    "SVM",
    "Gradient Boosting",
    "MLP",
    "1D CNN",
    "2D CNN",
]


def _canonical_family(model_name: str, fs_code: str) -> str:
    low = str(model_name).lower()
    if "logistic" in low or "logreg" in low:
        return "Logistic Regression"
    if "linear discriminant" in low or low == "lda":
        return "LDA"
    if "naive" in low or "nb" in low:
        return "Naive Bayes"
    if "decision" in low:
        return "Decision Tree"
    if "random forest" in low or "randomforest" in low:
        return "Random Forest"
    if "k-nearest" in low or "knn" in low or "k-nn" in low or "k nearest" in low:
        return "k-NN"
    if "svm" in low or "support vector" in low:
        return "SVM"
    if "gradient" in low or "histgrad" in low or "boost" in low:
        return "Gradient Boosting"
    if "mlp" in low or "multilayer" in low:
        return "MLP"
    if "1d" in low:
        return "1D CNN"
    if "cnn" in low or "convolutional" in low:
        return "2D CNN" if fs_code in ("FS2", "FS4") else "1D CNN"
    return model_name


def _clean_num(val):
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _pick_existing_figures(fs_code: str) -> list[str]:
    """Select 2-3 high-signal existing PNG figures per FS relative to ROOT."""
    candidates_map = {
        "FS1": [
            "results/FS1/figures/feature_variance_map.png",
            "results/FS1/figures/confusion_matrix_best.png",
            "results/FS1/figures/clustering_pca_umap_2d.png",
        ],
        "FS2": [
            "results/FS2/phase1_verification_figure.png",
            "results/FS2/confusion_matrices/cm_gradient_boosting.png",
            "results/FS2/figures/cluster_contingency_heatmaps.png",
        ],
        "FS3": [
            "results/FS3/phase1_verification_figure.png",
            "results/FS3/confusion_matrices/cm_multilayer_perceptron_mlp.png",
            "results/FS3/figures/cluster_contingency_heatmap.png",
        ],
        "FS4": [
            "results/FS4/figures/01_original_and_contour.png",
            "results/FS4/figures/10_cnn_test_confusion_matrix.png",
            "results/FS4/figures/05_hierarchical_K10_contingency.png",
        ],
        "FS5": [
            "results/FS5/classification/7_gradient_boosting/cm_gradient_boosting_b2.png",
            "results/FS5/clustering/1_k_means_clustering/k_means_contingency_matrix.png",
            "results/FS5/clustering/pca_visualization.png",
        ],
        "FS6": [
            "results/FS6/1_raw_vs_contour.png",
            "results/FS6/classification/5_gradient_boosting/final_test_confusion_matrix.png",
            "results/FS6/clustering/1_k_means_clustering/11_contingency_k10_percentages.png",
        ],
        "FS7": [
            "results/FS7/1_ring_geometry_map.png",
            "results/FS7/classification/9_cnn/final_test_confusion_matrix.png",
            "results/FS7/clustering/3_agglomerative_hierarchical_clustering/1_agglomerative_sweep.png",
        ],
        "FS8": [
            "results/FS8/1_ring_geometry_map.png",
            "results/FS8/classification/9_cnn/final_test_confusion_matrix.png",
            "results/FS8/clustering/1_k_means_clustering/2_contingency_k10_vs_best.png",
        ],
        "FS9": [
            "results/FS9/1_ring_geometry_map.png",
            "results/FS9/classification/8_mlp/final_test_confusion_matrix.png",
            "results/FS9/clustering/5_spectral_clustering/1_spectral_sweep.png",
        ],
        "FS10": [
            "results/FS10/0_original_vs_reconstructed.png",
            "results/FS10/classification/9_mlp/final_test_confusion_matrix.png",
            "results/FS10/3_latent_2d_projection.png",
        ],
    }
    picked = []
    for rel in candidates_map.get(fs_code, []):
        p = ROOT / rel
        if p.exists():
            picked.append(rel)
    # Fallback lookup if any specific filename differs
    if len(picked) < 3:
        all_pngs = sorted(glob.glob(str(RESULTS / fs_code / "**" / "*.png"), recursive=True))
        for kw in ("geometry", "contour", "reconstruct", "confusion", "contingency", "sweep"):
            if len(picked) >= 3:
                break
            match = next(
                (
                    str(Path(x).relative_to(ROOT).as_posix())
                    for x in all_pngs
                    if kw in Path(x).name.lower()
                    and str(Path(x).relative_to(ROOT).as_posix()) not in picked
                ),
                None,
            )
            if match:
                picked.append(match)
    return picked[:3]


def load_fs_bundle() -> dict:
    bundle: dict = {"feature_spaces": {}}

    for i in range(1, 11):
        fs_code = f"FS{i}"
        meta = dict(FS_META[fs_code])
        tdir = RESULTS / fs_code / "tables"

        # Classification
        cls_rows = []
        cls_csv = tdir / "classification_summary.csv"
        if cls_csv.exists():
            df = pd.read_csv(cls_csv)
            # Load optional JSON metadata (FS7-FS10) or details JSON (FS1)
            details_map = {}
            det_p = tdir / "classification_details.json"
            if det_p.exists():
                details_map = json.load(open(det_p, encoding="utf-8"))
            else:
                for jp in glob.glob(str(RESULTS / fs_code / "classification" / "*" / "metrics.json")):
                    d = json.load(open(jp, encoding="utf-8"))
                    details_map[str(d.get("model", ""))] = d

            for _, r in df.iterrows():
                if "Model" in df.columns:
                    mname = str(r["Model"])
                    val_acc = _clean_num(r.get("Val Accuracy (%)"))
                    test_acc = _clean_num(r.get("Test Accuracy (%)"))
                    macro_f1 = _clean_num(r.get("Macro F1"))
                    macro_prec = _clean_num(r.get("Macro Precision"))
                    macro_rec = _clean_num(r.get("Macro Recall"))
                    roc_auc = _clean_num(r.get("ROC-AUC (Macro OVR)"))
                    train_time = _clean_num(r.get("Train Time (s)"))
                    latency = _clean_num(r.get("Inference Latency (ms/1k)"))
                    size_mb = _clean_num(r.get("Model Size (MB)"))
                else:
                    # FS3 lowercase schema
                    mname = str(r["model"])
                    val_acc = _clean_num(r.get("val_accuracy"))
                    val_acc = val_acc * 100.0 if val_acc is not None else None
                    test_acc = _clean_num(r.get("test_accuracy"))
                    test_acc = test_acc * 100.0 if test_acc is not None else None
                    macro_f1 = _clean_num(r.get("test_f1_macro"))
                    macro_prec = _clean_num(r.get("test_precision_macro"))
                    macro_rec = _clean_num(r.get("test_recall_macro"))
                    roc_auc = _clean_num(r.get("test_roc_auc_ovr_macro"))
                    train_time = _clean_num(r.get("train_time_s"))
                    latency = _clean_num(r.get("test_infer_ms_per_1000"))
                    size_mb = None

                fam = _canonical_family(mname, fs_code)
                d_info = details_map.get(mname, {})
                cls_rows.append(
                    {
                        "model": mname,
                        "family": fam,
                        "is_2d_cnn": fam == "2D CNN",
                        "val_acc": val_acc,
                        "test_acc": test_acc,
                        "macro_f1": macro_f1,
                        "macro_prec": macro_prec,
                        "macro_rec": macro_rec,
                        "roc_auc": roc_auc,
                        "train_time_s": train_time,
                        "latency_ms_1k": latency,
                        "model_size_mb": size_mb,
                        "best_params": d_info.get("best_params") or d_info.get("settings"),
                        "best_cohort": d_info.get("best_cohort"),
                        "n_components": d_info.get("n_components"),
                        "most_confused_pair": d_info.get("most_confused_pair"),
                    }
                )

        cls_rows.sort(key=lambda x: (x["test_acc"] if x["test_acc"] is not None else -1), reverse=True)
        best_cls_overall = cls_rows[0] if cls_rows else None
        feat_only = [c for c in cls_rows if not c["is_2d_cnn"]]
        best_cls_feat = feat_only[0] if feat_only else best_cls_overall
        best_2d_cnn = next((c for c in cls_rows if c["is_2d_cnn"]), None)

        # Clustering
        clu_rows = []
        if (tdir / "clustering_metrics.csv").exists():
            dfc = pd.read_csv(tdir / "clustering_metrics.csv")
            if "Algorithm" in dfc.columns:
                for _, r in dfc.iterrows():
                    clu_rows.append(
                        {
                            "algorithm": str(r["Algorithm"]),
                            "clusters": _clean_num(r.get("Clusters")),
                            "silhouette": _clean_num(r.get("Silhouette Score")),
                            "davies_bouldin": _clean_num(r.get("Davies-Bouldin Index")),
                            "calinski_harabasz": _clean_num(r.get("Calinski-Harabasz Index")),
                            "ari": _clean_num(r.get("Adjusted Rand Index (ARI)")),
                            "nmi": _clean_num(r.get("Normalized Mutual Info (NMI)")),
                            "homogeneity": _clean_num(r.get("Homogeneity")),
                            "completeness": _clean_num(r.get("Completeness")),
                            "v_measure": _clean_num(r.get("V-Measure")),
                            "purity": _clean_num(r.get("Purity")),
                            "noise_pct": _clean_num(r.get("Noise (%)")),
                            "fit_time_s": _clean_num(r.get("Fit Time (s)")),
                            "n_components": None,
                            "best_k_ari": None,
                            "best_ari_sweep": None,
                        }
                    )
            else:
                # FS3 lowercase schema
                k10 = dfc[dfc["setting"] == "k=10"]
                db = dfc[dfc["method"] == "DBSCAN"].sort_values("ARI", ascending=False).head(1)
                for _, r in pd.concat([k10, db], ignore_index=True).iterrows():
                    nf = _clean_num(r.get("noise_fraction"))
                    clu_rows.append(
                        {
                            "algorithm": str(r["method"]),
                            "clusters": _clean_num(r.get("n_clusters")),
                            "silhouette": _clean_num(r.get("silhouette")),
                            "davies_bouldin": _clean_num(r.get("davies_bouldin")),
                            "calinski_harabasz": _clean_num(r.get("calinski_harabasz")),
                            "ari": _clean_num(r.get("ARI")),
                            "nmi": _clean_num(r.get("NMI")),
                            "homogeneity": _clean_num(r.get("homogeneity")),
                            "completeness": _clean_num(r.get("completeness")),
                            "v_measure": _clean_num(r.get("v_measure")),
                            "purity": None,
                            "noise_pct": nf * 100.0 if nf is not None else 0.0,
                            "fit_time_s": _clean_num(r.get("fit_time_s")),
                            "n_components": None,
                            "best_k_ari": None,
                            "best_ari_sweep": None,
                        }
                    )
        elif (tdir / "clustering_summary.csv").exists():
            dfc = pd.read_csv(tdir / "clustering_summary.csv")
            jmap = {}
            for jp in glob.glob(str(RESULTS / fs_code / "clustering" / "*" / "metrics.json")):
                d = json.load(open(jp, encoding="utf-8"))
                jmap[str(d.get("model", "")).lower()] = d
            for _, r in dfc.iterrows():
                mname = str(r["Model"])
                j = jmap.get(mname.lower(), {})
                is_db = "dbscan" in mname.lower()
                clu_rows.append(
                    {
                        "algorithm": mname,
                        "clusters": _clean_num(r.get("Best_k_ARI")) if is_db else 10.0,
                        "silhouette": _clean_num(r.get("k10_Silhouette")),
                        "davies_bouldin": _clean_num(r.get("k10_DB")),
                        "calinski_harabasz": None,
                        "ari": _clean_num(r.get("k10_ARI")),
                        "nmi": _clean_num(r.get("k10_NMI")),
                        "homogeneity": None,
                        "completeness": None,
                        "v_measure": None,
                        "purity": _clean_num(r.get("k10_Purity")),
                        "noise_pct": None,
                        "fit_time_s": _clean_num(j.get("runtime_s")),
                        "n_components": _clean_num(r.get("n_components")),
                        "best_k_ari": _clean_num(r.get("Best_k_ARI")),
                        "best_ari_sweep": _clean_num(r.get("Best_ARI")),
                    }
                )

        clu_rows.sort(key=lambda x: (x["ari"] if x["ari"] is not None else -1), reverse=True)
        best_clu_ari = clu_rows[0] if clu_rows else None
        clu_by_nmi = sorted(clu_rows, key=lambda x: (x["nmi"] if x["nmi"] is not None else -1), reverse=True)
        best_clu_nmi = clu_by_nmi[0] if clu_by_nmi else None

        meta["compression_ratio"] = round(784.0 / meta["dim"], 2)
        meta["classification"] = cls_rows
        meta["clustering"] = clu_rows
        meta["best_classifier_overall"] = best_cls_overall
        meta["best_classifier_feature_only"] = best_cls_feat
        meta["best_2d_cnn"] = best_2d_cnn
        meta["best_clustering_ari"] = best_clu_ari
        meta["best_clustering_nmi"] = best_clu_nmi
        meta["selected_figures"] = _pick_existing_figures(fs_code)

        bundle["feature_spaces"][fs_code] = meta

    return bundle


def make_fig01_pipeline() -> None:
    """Two-phase experimental architecture diagram."""
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec=NAVY, lw=1.4, tc=NAVY, fontsize_t=9.2, fontsize_b=7.8):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=fontsize_t, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=fontsize_b, color="#334155")

    def arrow(x1, y1, x2, y2, color=SLATE, lw=1.4):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))

    ax.text(50, 51.8, "EE5130 Two-Phase Experimental Pipeline Architecture (FS1–FS10)", ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)

    box(2, 23, 15, 16, "MNIST Raw CSV", "60,000 train\n10,000 test\n28×28 grayscale\n(0–255 → [0,1])", fc="#EFF6FF", ec=NAVY)
    box(21, 23, 17, 16, "Anti-Leakage Split", "Stratified 90/10\n54,000 train\n6,000 val\n10,000 test (locked)\nSEED = 42", fc="#ECFEFF", ec=TEAL, tc="#0F766E")

    # Phase 1
    p1_bg = FancyBboxPatch((42, 27), 30, 21.5, boxstyle="round,pad=0.5,rounding_size=1.5", fc="#F8FAFC", ec="#94A3B8", lw=1.0, ls="--")
    ax.add_patch(p1_bg)
    ax.text(57, 47.0, "PHASE 1: Raw vs. Contour (Individual)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE)
    box(44, 37.5, 26, 7.6, "Path A: Raw Grayscale", "FS1: 784 px | FS2: 56 Sum (+2D CNN)\nFS3: 14 Concentric Ring Means", fc="#FFFFFF", ec=NAVY, fontsize_t=8.5, fontsize_b=7.3)
    box(44, 28.5, 26, 7.6, "Path B: 1 px Binary Contour", "FS4: 784 px (+2D CNN) | FS5: 56 Sum\nFS6: 14 Contour Ring Means", fc="#FFFFFF", ec=AMBER, tc="#B45309", fontsize_t=8.5, fontsize_b=7.3)

    # Decision Gate
    box(43, 16.5, 28, 7.5, "Key Observation Gate", "28×28 Raw ≈ Contour; 14-ring radial\nsymmetry caps accuracy near 66–71%", fc="#FEF3C7", ec=AMBER, tc="#92400E", fontsize_t=8.3, fontsize_b=7.1)

    # Phase 2
    p2_bg = FancyBboxPatch((42, 2.5), 30, 11.2, boxstyle="round,pad=0.5,rounding_size=1.5", fc="#F0FDF4", ec=TEAL, lw=1.1, ls="--")
    ax.add_patch(p2_bg)
    ax.text(57, 12.2, "PHASE 2: Raw-Only (Collaborative)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F766E")
    box(44, 3.8, 12.3, 7.0, "Directional Rings", "FS7: H-28\nFS8: V-28 | FS9: Q-56", fc="#FFFFFF", ec=TEAL, tc="#0F766E", fontsize_t=7.8, fontsize_b=7.0)
    box(57.7, 3.8, 12.3, 7.0, "Learned Latent", "FS10: Deep AE\n+ PCA (24D)", fc="#FFFFFF", ec=CORAL, tc="#991B1B", fontsize_t=7.8, fontsize_b=7.0)

    # Downstream Evaluation
    box(76.5, 28, 21, 16, "Part A: Supervised", "LogReg, LDA, NB, DT,\nRF, k-NN, SVM, HistGB,\nMLP, 1D/2D CNN\nMacro F1, Acc, AUC,\nLatency & Size", fc="#EFF6FF", ec=NAVY, fontsize_t=9.0, fontsize_b=7.4)
    box(76.5, 7, 21, 16, "Part B: Unsupervised", "k-Means, Mini-Batch,\nGMM, Agglom. (Ward),\nSpectral, DBSCAN\nSil, DB, CH, ARI,\nNMI, Purity (no labels)", fc="#FFF7ED", ec=AMBER, tc="#9A3412", fontsize_t=9.0, fontsize_b=7.4)

    arrow(17.5, 31, 20.5, 31)
    arrow(38.5, 35, 43.5, 41)
    arrow(38.5, 31, 43.5, 32)
    arrow(57, 28.0, 57, 24.4, color=AMBER)
    arrow(57, 16.0, 57, 11.4, color=TEAL)
    arrow(70.5, 41, 76.0, 38)
    arrow(70.5, 32, 76.0, 34)
    arrow(70.5, 7.3, 76.0, 14)
    arrow(70.5, 7.3, 76.0, 30, color=TEAL)
    arrow(70.5, 32, 76.0, 18, color=AMBER)

    ax.text(50, 0.8, "Note: All fitted transforms (StandardScaler, PCA, Autoencoder) and affine augmentations are applied strictly to the training partition only.", ha="center", va="center", fontsize=7.8, style="italic", color=SLATE)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_pipeline_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig02_raw_vs_contour(bundle: dict) -> None:
    fs = bundle["feature_spaces"]
    pairs = [("784D\n(FS1 vs FS4)", "FS1", "FS4"), ("56D\n(FS2 vs FS5)", "FS2", "FS5"), ("14D\n(FS3 vs FS6)", "FS3", "FS6")]
    labels = [p[0] for p in pairs]
    x = np.arange(len(pairs))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))

    # Panel A: Best feature-vector classification test accuracy
    raw_cls = [fs[p[1]]["best_classifier_feature_only"]["test_acc"] for p in pairs]
    con_cls = [fs[p[2]]["best_classifier_feature_only"]["test_acc"] for p in pairs]
    b1 = axes[0].bar(x - w / 2, raw_cls, w, label="Path A: Raw Grayscale", color=NAVY)
    b2 = axes[0].bar(x + w / 2, con_cls, w, label="Path B: 1 px Contour", color=AMBER)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(50, 107)
    axes[0].set_ylabel("Best Test Accuracy (%)")
    axes[0].set_title("(a) Best Feature-Vector Classifier\n(Raw vs. Contour)")
    axes[0].grid(axis="y", ls="--", alpha=0.4)
    axes[0].legend(frameon=True, fontsize=8.5)
    for bars in (b1, b2):
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

    # Panel B: Best clustering NMI
    raw_nmi = [fs[p[1]]["best_clustering_nmi"]["nmi"] for p in pairs]
    con_nmi = [fs[p[2]]["best_clustering_nmi"]["nmi"] for p in pairs]
    c1 = axes[1].bar(x - w / 2, raw_nmi, w, label="Path A: Raw Grayscale", color=TEAL)
    c2 = axes[1].bar(x + w / 2, con_nmi, w, label="Path B: 1 px Contour", color="#E07A5F")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 0.72)
    axes[1].set_ylabel("Best Clustering NMI")
    axes[1].set_title("(b) Best Clustering NMI\n(Raw vs. Contour, k=10)")
    axes[1].grid(axis="y", ls="--", alpha=0.4)
    axes[1].legend(frameon=True, fontsize=8.5)
    for bars in (c1, c2):
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Phase 1 Ablation: Raw Grayscale vs. 1 px Binary Contours at Matched Dimensionality", fontsize=12.5, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_raw_vs_contour_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig03_pareto(bundle: dict) -> None:
    fs = bundle["feature_spaces"]
    fig, ax = plt.subplots(figsize=(9.8, 5.4))

    color_map = {"Phase 1 Raw": NAVY, "Phase 1 Contour": AMBER, "Phase 2 Directional": TEAL, "Phase 2 Learned (AE)": CORAL}
    offsets = {
        "FS1": (-62, -16),
        "FS2": (-108, 0),
        "FS3": (8, -12),
        "FS4": (-62, 10),
        "FS5": (8, -12),
        "FS6": (8, 8),
        "FS7": (8, 8),
        "FS8": (8, -13),
        "FS9": (8, 7),
        "FS10": (8, -10),
    }

    plotted_labels = set()
    for code, m in fs.items():
        if code in ("FS1", "FS2", "FS3"):
            grp = "Phase 1 Raw"
        elif code in ("FS4", "FS5", "FS6"):
            grp = "Phase 1 Contour"
        elif code in ("FS7", "FS8", "FS9"):
            grp = "Phase 2 Directional"
        else:
            grp = "Phase 2 Learned (AE)"
        best = m["best_classifier_feature_only"]
        y = best["test_acc"]
        x = m["dim"]
        lbl = grp if grp not in plotted_labels else None
        plotted_labels.add(grp)
        ax.scatter(x, y, s=160 if code in ("FS9", "FS10") else 115, color=color_map[grp], edgecolors="white", linewidth=1.3, zorder=5, label=lbl)
        dx, dy = offsets.get(code, (6, 6))
        ax.annotate(f"{code} ({x}D, {y:.2f}%)", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.3, fontweight="bold" if code in ("FS9", "FS10") else "normal", color="#1E293B")

    # 2D CNN reference line (FS2 Raw 2D CNN = 99.61%)
    raw_2d = fs["FS2"]["best_2d_cnn"]
    if raw_2d:
        ax.axhline(raw_2d["test_acc"], color="#64748B", ls="--", lw=1.3, zorder=2)
        ax.text(13, raw_2d["test_acc"] + 0.45, f"Unreduced 2D Raw CNN Reference (FS2): {raw_2d['test_acc']:.2f}% (28×28 image)", fontsize=8.2, color="#475569", style="italic")

    ax.set_xscale("log")
    ax.set_xticks([14, 24, 28, 56, 784])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(11, 1150)
    ax.set_ylim(62, 102.5)
    ax.set_xlabel("Feature Space Dimensionality (log scale)")
    ax.set_ylabel("Best Feature-Vector Test Accuracy (%)")
    ax.set_title("Dimensionality vs. Classification Accuracy Pareto Frontier (FS1–FS10)", color=NAVY)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_dim_vs_accuracy_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig04_clustering(bundle: dict) -> None:
    fs = bundle["feature_spaces"]
    codes = [f"FS{i}" for i in range(1, 11)]
    aris = [fs[c]["best_clustering_ari"]["ari"] for c in codes]
    nmis = [fs[c]["best_clustering_nmi"]["nmi"] for c in codes]
    algs = [fs[c]["best_clustering_ari"]["algorithm"].replace(" Clustering", "").replace("Gaussian Mixture Model (GMM)", "GMM").replace("Agglomerative (Ward)", "Ward").replace("Hierarchical (Ward)", "Ward").replace("Agglomerative", "Agglom.") for c in codes]

    x = np.arange(len(codes))
    w = 0.37
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    b1 = ax.bar(x - w / 2, aris, w, label="Best ARI (k=10)", color=NAVY)
    b2 = ax.bar(x + w / 2, nmis, w, label="Best NMI (k=10)", color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({fs[c]['dim']}D)\n{a[:12]}" for c, a in zip(codes, algs)], fontsize=8.1)
    ax.set_ylabel("External Clustering Score")
    ax.set_ylim(0, 0.92)
    ax.set_title("Best Unsupervised Clustering Quality Across All 10 Feature Spaces (No Labels Used in Fitting)", color=NAVY)
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.1, rotation=90)
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.1, rotation=90)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_cross_fs_clustering.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig05_heatmap(bundle: dict) -> None:
    fs = bundle["feature_spaces"]
    codes = [f"FS{i}" for i in range(1, 11)]
    mat = pd.DataFrame(index=MODEL_FAMILIES, columns=codes, dtype=float)
    for c in codes:
        for row in fs[c]["classification"]:
            fam = row["family"]
            if fam in mat.index and row["test_acc"] is not None:
                cur = mat.loc[fam, c]
                if pd.isna(cur) or row["test_acc"] > cur:
                    mat.loc[fam, c] = row["test_acc"]

    fig, ax = plt.subplots(figsize=(11.4, 6.2))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.6,
        linecolor="#E2E8F0",
        vmin=48,
        vmax=100,
        cbar_kws={"label": "Test Accuracy (%)"},
        mask=mat.isna(),
        ax=ax,
    )
    ax.set_facecolor("#F1F5F9")
    ax.set_title("Model Family × Feature Space Test Accuracy Matrix (%) — FS1–FS10\n(Blank cells = model not evaluated / not applicable for that representation)", color=NAVY, pad=12)
    ax.set_xlabel("Feature Space")
    ax.set_ylabel("Model Family")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_model_family_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig06_cost(bundle: dict) -> None:
    fs = bundle["feature_spaces"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    pts = []
    for i in range(1, 11):
        code = f"FS{i}"
        best = fs[code]["best_classifier_feature_only"]
        if best:
            pts.append((code, best["family"], best["test_acc"], best["train_time_s"], best["latency_ms_1k"], fs[code]["phase"]))
    # Also plot FS2 2D CNN reference
    c2 = fs["FS2"]["best_2d_cnn"]
    if c2:
        pts.append(("FS2-2DCNN", "2D CNN", c2["test_acc"], c2["train_time_s"], c2["latency_ms_1k"], "2D Ref"))

    cmap = {"Phase 1": NAVY, "Phase 2": TEAL, "2D Ref": CORAL}
    for code, fam, acc, tr, lat, grp in pts:
        if tr and tr > 0:
            axes[0].scatter(tr, acc, s=110, color=cmap[grp], edgecolors="white", lw=1.2, zorder=4)
            axes[0].annotate(f"{code}\n({fam})", (tr, acc), xytext=(6, -4), textcoords="offset points", fontsize=7.1)
        if lat and lat > 0:
            axes[1].scatter(lat, acc, s=110, color=cmap[grp], edgecolors="white", lw=1.2, zorder=4)
            axes[1].annotate(f"{code}\n({fam})", (lat, acc), xytext=(6, -4), textcoords="offset points", fontsize=7.1)

    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training Time (s, log scale)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("(a) Accuracy vs. Training Time")
    axes[0].set_ylim(62, 102)
    axes[0].grid(True, which="both", ls="--", alpha=0.35)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Inference Latency (ms / 1,000 images, log scale)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("(b) Accuracy vs. Inference Latency")
    axes[1].set_ylim(62, 102)
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    handles = [mpatches.Patch(color=v, label=k) for k, v in cmap.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=True)
    fig.suptitle("Accuracy vs. Computational Cost Trade-Off (Winning Models per Feature Space)", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_accuracy_vs_cost.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    bundle = load_fs_bundle()
    out_json = OUT_DIR / "report_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    print(f"[OK] Saved {out_json}")

    make_fig01_pipeline()
    make_fig02_raw_vs_contour(bundle)
    make_fig03_pareto(bundle)
    make_fig04_clustering(bundle)
    make_fig05_heatmap(bundle)
    make_fig06_cost(bundle)

    print("\n--- CROSS-FS SUMMARY ---")
    for i in range(1, 11):
        c = f"FS{i}"
        m = bundle["feature_spaces"][c]
        bf = m["best_classifier_feature_only"]
        bc = m["best_clustering_ari"]
        bn = m["best_clustering_nmi"]
        print(
            f"{c:4s} ({m['dim']:3d}D, {m['path_type']:13s}) | "
            f"Best Cls: {bf['family']:18s} {bf['test_acc']:6.2f}% | "
            f"Best Clu: ARI={bc['ari']:.3f} ({bc['algorithm'][:12]}) / NMI={bn['nmi']:.3f} | "
            f"Figs={len(m['selected_figures'])}"
        )


if __name__ == "__main__":
    main()
