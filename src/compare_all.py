"""Cross-Representation Aggregator & Master Leaderboard Generator (FS1–FS10).

Scans results/FS1/ through results/FS10/ and compiles unified comparative leaderboards
for both supervised classification and unsupervised clustering across all 10 feature spaces.

Usage:
    python -m src.compare_all
"""

from pathlib import Path
import re
import pandas as pd


def _fs_sort_key(name: str) -> tuple[int, str]:
    m = re.match(r"FS(\d+)$", name.upper())
    return (int(m.group(1)), name) if m else (999, name)


def _normalize_classification(df: pd.DataFrame, submodule: str) -> pd.DataFrame:
    """Normalize classification CSV schemas (standard + FS3 lowercase format)."""
    if "Model" in df.columns:
        out = df.copy()
        out.insert(0, "Submodule", submodule)
        return out

    # FS3 lowercase schema
    out = pd.DataFrame(
        {
            "Submodule": submodule,
            "Model": df["model"],
            "Representation": "Raw Concentric Ring Means (FS3 - 14D)",
            "Val Accuracy (%)": df["val_accuracy"] * 100.0,
            "Test Accuracy (%)": df["test_accuracy"] * 100.0,
            "Macro F1": df["test_f1_macro"],
            "Weighted F1": df["test_f1_weighted"],
            "Micro F1": df["test_accuracy"],
            "Macro Precision": df["test_precision_macro"],
            "Macro Recall": df["test_recall_macro"],
            "ROC-AUC (Macro OVR)": df["test_roc_auc_ovr_macro"],
            "Train Time (s)": df["train_time_s"],
            "Inference Latency (ms/1k)": df["test_infer_ms_per_1000"],
            "Model Size (MB)": float("nan"),
        }
    )
    return out


def _normalize_clustering(df: pd.DataFrame, submodule: str) -> pd.DataFrame:
    """Normalize clustering CSV schemas (clustering_metrics.csv & clustering_summary.csv)."""
    if "Algorithm" in df.columns:
        # FS1, FS2, FS4, FS5
        out = pd.DataFrame(
            {
                "Submodule": submodule,
                "Algorithm": df["Algorithm"],
                "Clusters": df.get("Clusters"),
                "Silhouette Score": df.get("Silhouette Score"),
                "Davies-Bouldin Index": df.get("Davies-Bouldin Index"),
                "Calinski-Harabasz Index": df.get("Calinski-Harabasz Index"),
                "Adjusted Rand Index (ARI)": df.get("Adjusted Rand Index (ARI)"),
                "Normalized Mutual Info (NMI)": df.get("Normalized Mutual Info (NMI)"),
                "Purity": df.get("Purity"),
                "Fit Time (s)": df.get("Fit Time (s)"),
            }
        )
        return out

    if "method" in df.columns:
        # FS3 lowercase schema — keep k=10 rows + best DBSCAN row by ARI
        k10 = df[df["setting"] == "k=10"]
        db = df[df["method"] == "DBSCAN"].sort_values("ARI", ascending=False).head(1)
        sub = pd.concat([k10, db], ignore_index=True)
        out = pd.DataFrame(
            {
                "Submodule": submodule,
                "Algorithm": sub["method"],
                "Clusters": sub["n_clusters"],
                "Silhouette Score": sub["silhouette"],
                "Davies-Bouldin Index": sub["davies_bouldin"],
                "Calinski-Harabasz Index": sub["calinski_harabasz"],
                "Adjusted Rand Index (ARI)": sub["ARI"],
                "Normalized Mutual Info (NMI)": sub["NMI"],
                "Purity": float("nan"),
                "Fit Time (s)": sub["fit_time_s"],
            }
        )
        return out

    # FS6–FS10 clustering_summary.csv schema
    out = pd.DataFrame(
        {
            "Submodule": submodule,
            "Algorithm": df["Model"],
            "Clusters": df.apply(
                lambda r: 10 if "dbscan" not in str(r["Model"]).lower() else r.get("Best_k_ARI"),
                axis=1,
            ),
            "Silhouette Score": df.get("k10_Silhouette"),
            "Davies-Bouldin Index": df.get("k10_DB"),
            "Calinski-Harabasz Index": float("nan"),
            "Adjusted Rand Index (ARI)": df.get("k10_ARI"),
            "Normalized Mutual Info (NMI)": df.get("k10_NMI"),
            "Purity": df.get("k10_Purity"),
            "Fit Time (s)": float("nan"),
        }
    )
    return out


def aggregate_classification(results_root: Path) -> pd.DataFrame | None:
    """Aggregate all available classification summary tables across FS1–FS10."""
    dfs = []
    fs_dirs = sorted(
        [d for d in results_root.iterdir() if d.is_dir() and re.match(r"FS\d+$", d.name, re.I)],
        key=lambda p: _fs_sort_key(p.name),
    )
    for d in fs_dirs:
        csv_path = d / "tables" / "classification_summary.csv"
        if not csv_path.exists():
            continue
        try:
            raw = pd.read_csv(csv_path)
            dfs.append(_normalize_classification(raw, d.name.upper()))
        except Exception as e:
            print(f"[!] Error reading {csv_path}: {e}")

    if not dfs:
        print("[!] No classification summary tables found.")
        return None

    master_df = pd.concat(dfs, ignore_index=True)
    master_df = master_df.sort_values(
        by=["Test Accuracy (%)", "Macro F1"], ascending=[False, False], na_position="last"
    ).reset_index(drop=True)
    master_df.index = master_df.index + 1
    master_df.index.name = "Global Rank"
    return master_df


def aggregate_clustering(results_root: Path) -> pd.DataFrame | None:
    """Aggregate all available clustering metric tables across FS1–FS10."""
    dfs = []
    fs_dirs = sorted(
        [d for d in results_root.iterdir() if d.is_dir() and re.match(r"FS\d+$", d.name, re.I)],
        key=lambda p: _fs_sort_key(p.name),
    )
    for d in fs_dirs:
        tables = d / "tables"
        candidates = [tables / "clustering_metrics.csv", tables / "clustering_summary.csv"]
        csv_path = next((p for p in candidates if p.exists()), None)
        if csv_path is None:
            continue
        try:
            raw = pd.read_csv(csv_path)
            dfs.append(_normalize_clustering(raw, d.name.upper()))
        except Exception as e:
            print(f"[!] Error reading {csv_path}: {e}")

    if not dfs:
        print("[!] No clustering metric tables found.")
        return None

    master_df = pd.concat(dfs, ignore_index=True)
    master_df = master_df.sort_values(
        by=["Normalized Mutual Info (NMI)", "Adjusted Rand Index (ARI)"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)
    master_df.index = master_df.index + 1
    master_df.index.name = "Global Rank"
    return master_df


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results_root = root / "results"
    output_tables = results_root / "master_tables"
    output_tables.mkdir(parents=True, exist_ok=True)

    print("=" * 84)
    print(" EE5130 MINI PROJECT: CROSS-REPRESENTATION MASTER COMPARATOR (FS1–FS10)")
    print("=" * 84)

    cls_df = aggregate_classification(results_root)
    if cls_df is not None:
        save_path = output_tables / "master_classification_leaderboard.csv"
        cls_df.to_csv(save_path)
        print(f"\n[+] Master Classification Leaderboard generated ({len(cls_df)} model runs).")
        top_cols = ["Submodule", "Model", "Test Accuracy (%)", "Macro F1", "ROC-AUC (Macro OVR)"]
        print(cls_df[[c for c in top_cols if c in cls_df.columns]].head(15).to_string())
        print(f"    Saved to: {save_path}")

    clu_df = aggregate_clustering(results_root)
    if clu_df is not None:
        save_path = output_tables / "master_clustering_leaderboard.csv"
        clu_df.to_csv(save_path)
        print(f"\n[+] Master Clustering Leaderboard generated ({len(clu_df)} clustering runs).")
        top_cols = [
            "Submodule",
            "Algorithm",
            "Clusters",
            "Silhouette Score",
            "Adjusted Rand Index (ARI)",
            "Normalized Mutual Info (NMI)",
        ]
        print(clu_df[[c for c in top_cols if c in clu_df.columns]].head(15).to_string())
        print(f"    Saved to: {save_path}")

    present_modules = sorted(
        {
            p.parent.parent.name.upper()
            for p in results_root.glob("FS*/tables/*.csv")
            if re.match(r"FS\d+$", p.parent.parent.name, re.I)
        },
        key=_fs_sort_key,
    )
    all_expected = [f"FS{i}" for i in range(1, 11)]
    pending = [m for m in all_expected if m not in present_modules]
    print("\n" + "=" * 84)
    print(f"Integration Status: {len(present_modules)}/10 modules active -> {', '.join(present_modules)}")
    if pending:
        print(f"  - Pending: {', '.join(pending)}")
    else:
        print("  - ALL 10 feature spaces (FS1–FS10) integrated successfully!")
    print("=" * 84)


if __name__ == "__main__":
    main()
