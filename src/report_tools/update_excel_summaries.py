"""Populate and fix all 10 Excel Analysis Summaries (FS1–FS10).

Preserves the exact EE5130 Results Tracker template formatting, column widths,
comments, color fills, and Excel formulas (Col L Overfit gap, Col N Rank by F1/ARI).

Key actions:
  1. Fix commit f148bbf bug: move the existing B2/FS5 tracker from
     `summary/FS6 - Analysis Summary.xlsx` to `summary/FS5 - Analysis Summary.xlsx`,
     updating owner to `W.D.M.G.D.C. Wijewardhane` and FS label to `FS5 (B2)`.
  2. Update owner/feature labels in existing `FS2` and `FS3` trackers to proper
     full names (`L.R.Y. Perera`, `P.M.A. Senevirathna`) without altering metrics.
  3. Populate `FS1`, `FS4`, `FS6`, and create `FS7`, `FS8`, `FS9`, `FS10` from
     verified CSV and JSON result files in `results/FS*/`.
"""

from pathlib import Path
import glob
import json
import shutil
import warnings
import pandas as pd
import openpyxl

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_DIR = ROOT / "summary"
RESULTS_DIR = ROOT / "results"
TEMPLATE_PATH = SUMMARY_DIR / "FS4 - Analysis Summary.xlsx"

# Canonical row mapping in the template
CLS_ROW_MAP = {
    "logistic": 10,
    "k-nearest": 11,
    "k_nearest": 11,
    "knn": 11,
    "k-nn": 11,
    "support vector": 12,
    "svm": 12,
    "decision tree": 13,
    "random forest": 14,
    "naive bayes": 15,
    "gaussian nb": 15,
    "linear discriminant": 16,
    "lda": 16,
    "gradient boosting": 17,
    "histgradboost": 17,
    "mlp": 18,
    "multilayer perceptron": 18,
    "1d convolutional": 19,
    "convolutional neural network": 19,
    "cnn": 19,
}

CLU_ROW_MAP = {
    "mini-batch": 28,
    "minibatch": 28,
    "k-means": 27,
    "kmeans": 27,
    "gaussian mixture": 29,
    "gmm": 29,
    "agglomerative": 30,
    "hierarchical": 30,
    "dbscan": 31,
    "spectral": 32,
}


def _match_row(name: str, mapping: dict[str, int]) -> int | None:
    low = str(name).lower()
    for key, row in mapping.items():
        if key in low:
            return row
    return None


def _clear_example_and_data(ws) -> None:
    """Clear example rows (9, 26) or stale text while preserving formulas in L/N."""
    for r in range(10, 23):
        for c in ("B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "M", "O"):
            ws[f"{c}{r}"].value = None
    for r in range(27, 35):
        for c in ("B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "O"):
            ws[f"{c}{r}"].value = None
    for r in range(37, 44):
        ws[f"B{r}"].value = None


def _set_pct(cell, val_pct: float | None) -> None:
    if val_pct is None or pd.isna(val_pct):
        return
    # Excel template expects fraction (e.g. 0.9396) with 0.00% format
    cell.value = float(val_pct) / 100.0


def _set_num(cell, val) -> None:
    if val is None or pd.isna(val):
        return
    cell.value = float(val)


def _fix_fs5_from_fs6() -> None:
    """Copy B2/FS5 content currently misplaced inside FS6 xlsx into FS5 xlsx."""
    fs6_path = SUMMARY_DIR / "FS6 - Analysis Summary.xlsx"
    fs5_path = SUMMARY_DIR / "FS5 - Analysis Summary.xlsx"
    wb = openpyxl.load_workbook(fs6_path)
    ws = wb.active
    b4_val = str(ws["B4"].value or "")
    if "B2" in b4_val or "56 row" in b4_val:
        ws["B3"].value = "W.D.M.G.D.C. Wijewardhane"
        ws["B4"].value = "FS5 (B2) · Contour · 56 row+column sums"
        wb.save(fs5_path)
        print("[OK] Moved misplaced B2/FS5 summary into FS5 - Analysis Summary.xlsx")
    else:
        print("[INFO] FS6 xlsx no longer holds B2 content; skipping copy to FS5.")


def _update_fs2_fs3_metadata() -> None:
    updates = [
        ("FS2 - Analysis Summary.xlsx", "L.R.Y. Perera", "FS2 (A2) · Raw · 56 row+column sums (+ 2-D CNN baseline)"),
        ("FS3 - Analysis Summary.xlsx", "P.M.A. Senevirathna", "FS3 (A3) · Raw · 14 concentric ring means"),
    ]
    for fn, owner, label in updates:
        p = SUMMARY_DIR / fn
        if not p.exists():
            continue
        wb = openpyxl.load_workbook(p)
        ws = wb.active
        ws["B3"].value = owner
        ws["B4"].value = label
        wb.save(p)
        print(f"[OK] Updated metadata in {fn} -> {owner}")


def _populate_from_standard_template(
    fs_code: str,
    owner: str,
    fs_label: str,
    split_note: str,
    notes: dict[int, str],
    extra_cls_details: dict | None = None,
    clu_override: list[dict] | None = None,
    template_bytes_path: Path | None = None,
) -> None:
    out_path = SUMMARY_DIR / f"{fs_code} - Analysis Summary.xlsx"
    src_tmpl = template_bytes_path or TEMPLATE_PATH
    # Load blank template safely (copy to temp path if overwriting FS4)
    tmp_path = None
    if out_path.resolve() == src_tmpl.resolve():
        tmp_path = SUMMARY_DIR / "_tmp_template.xlsx"
        shutil.copy2(src_tmpl, tmp_path)
        wb = openpyxl.load_workbook(tmp_path)
    else:
        wb = openpyxl.load_workbook(src_tmpl)

    ws = wb.active
    _clear_example_and_data(ws)
    ws["B3"].value = owner
    ws["B4"].value = fs_label
    ws["B5"].value = split_note

    # --- Classification ---
    cls_csv = RESULTS_DIR / fs_code / "tables" / "classification_summary.csv"
    if cls_csv.exists():
        df_cls = pd.read_csv(cls_csv)
        # Load optional per-model json details (FS7-FS10)
        json_map: dict[str, dict] = {}
        for jp in glob.glob(str(RESULTS_DIR / fs_code / "classification" / "*" / "metrics.json")):
            d = json.load(open(jp, encoding="utf-8"))
            json_map[str(d.get("model", "")).lower()] = d

        for _, row in df_cls.iterrows():
            mname = str(row["Model"])
            r = _match_row(mname, CLS_ROW_MAP)
            if r is None:
                continue
            detail = (extra_cls_details or {}).get(mname, {})
            jinfo = json_map.get(mname.lower(), {})
            settings = detail.get("settings") or jinfo.get("best_params") or row.get("Selected Settings") or ""
            cohort = jinfo.get("best_cohort")
            if cohort and settings:
                settings = f"{settings} [{cohort}]"
            elif cohort:
                settings = str(cohort)
            ws[f"B{r}"].value = str(settings) if settings else str(row.get("Representation", ""))
            train_acc = detail.get("train_acc_pct")
            if train_acc is None and "Train Accuracy Diagnostic (%)" in df_cls.columns:
                train_acc = row.get("Train Accuracy Diagnostic (%)")
            _set_pct(ws[f"C{r}"], train_acc)
            _set_pct(ws[f"D{r}"], row.get("Val Accuracy (%)"))
            _set_pct(ws[f"E{r}"], row.get("Test Accuracy (%)"))
            _set_num(ws[f"F{r}"], row.get("Macro Precision"))
            ws[f"F{r}"].number_format = "0.00%"
            _set_num(ws[f"G{r}"], row.get("Macro Recall"))
            ws[f"G{r}"].number_format = "0.00%"
            _set_num(ws[f"H{r}"], row.get("Macro F1"))
            ws[f"H{r}"].number_format = "0.00%"
            _set_num(ws[f"I{r}"], row.get("Train Time (s)"))
            lat_ms_1k = row.get("Inference Latency (ms/1k)")
            if pd.notna(lat_ms_1k):
                # Convert ms per 1k -> seconds per 10k images
                ws[f"J{r}"].value = float(lat_ms_1k) * 10.0 / 1000.0
            _set_num(ws[f"K{r}"], row.get("Model Size (MB)"))
            if detail.get("most_confused_pair"):
                ws[f"M{r}"].value = detail["most_confused_pair"]
            auc = row.get("ROC-AUC (Macro OVR)")
            note_parts = []
            if pd.notna(auc):
                note_parts.append(f"Macro OVR ROC-AUC={float(auc):.4f}")
            if "1d" in mname.lower():
                note_parts.append("1D CNN applied directly to ordered feature vector")
            elif "convolutional" in mname.lower() or mname.upper() == "CNN":
                note_parts.append("2D CNN applied to 28x28 spatial image grid")
            if jinfo.get("n_components"):
                note_parts.append(f"k={jinfo['n_components']} components")
            ws[f"O{r}"].value = "; ".join(note_parts) if note_parts else None
            # Keep exact label in Col A for row 19 if 1D CNN
            if r == 19 and "1d" in mname.lower():
                ws[f"A{r}"].value = "1D CNN (feature vector)"

    # --- Clustering ---
    if clu_override is not None:
        for item in clu_override:
            r = _match_row(item["Algorithm"], CLU_ROW_MAP)
            if r is None:
                continue
            ws[f"B{r}"].value = item.get("Settings", "")
            if item.get("Clusters") is not None:
                ws[f"C{r}"].value = int(item["Clusters"])
            _set_num(ws[f"D{r}"], item.get("Sil"))
            _set_num(ws[f"E{r}"], item.get("DB"))
            _set_num(ws[f"F{r}"], item.get("CH"))
            _set_num(ws[f"G{r}"], item.get("WCSS"))
            _set_num(ws[f"H{r}"], item.get("ARI"))
            _set_num(ws[f"I{r}"], item.get("NMI"))
            _set_num(ws[f"J{r}"], item.get("Purity"))
            _set_num(ws[f"K{r}"], item.get("Time"))
            if item.get("Noise") is not None:
                ws[f"L{r}"].value = float(item["Noise"]) / 100.0
            ws[f"M{r}"].value = item.get("LooksLike", "Partly")
            ws[f"O{r}"].value = item.get("Notes", "")
    else:
        clu_metrics_csv = RESULTS_DIR / fs_code / "tables" / "clustering_metrics.csv"
        clu_summary_csv = RESULTS_DIR / fs_code / "tables" / "clustering_summary.csv"
        if clu_metrics_csv.exists():
            dfc = pd.read_csv(clu_metrics_csv)
            for _, row in dfc.iterrows():
                r = _match_row(row["Algorithm"], CLU_ROW_MAP)
                if r is None:
                    continue
                ws[f"B{r}"].value = str(row.get("Settings", f"Clusters={row.get('Clusters','')}"))
                if pd.notna(row.get("Clusters")):
                    ws[f"C{r}"].value = int(row["Clusters"])
                _set_num(ws[f"D{r}"], row.get("Silhouette Score"))
                _set_num(ws[f"E{r}"], row.get("Davies-Bouldin Index"))
                _set_num(ws[f"F{r}"], row.get("Calinski-Harabasz Index"))
                _set_num(ws[f"G{r}"], row.get("WCSS"))
                _set_num(ws[f"H{r}"], row.get("Adjusted Rand Index (ARI)"))
                _set_num(ws[f"I{r}"], row.get("Normalized Mutual Info (NMI)"))
                _set_num(ws[f"J{r}"], row.get("Purity"))
                _set_num(ws[f"K{r}"], row.get("Fit Time (s)"))
                if pd.notna(row.get("Noise (%)")) and r == 31:
                    ws[f"L{r}"].value = float(row["Noise (%)"]) / 100.0
                ari = row.get("Adjusted Rand Index (ARI)")
                ws[f"M{r}"].value = "Mostly" if (pd.notna(ari) and ari >= 0.48) else ("Partly" if (pd.notna(ari) and ari >= 0.15) else "Weak / No")
                if "Selected by silhouette" in dfc.columns:
                    ws[f"O{r}"].value = f"PCA={int(row['PCA Components'])}, N={int(row['Clustering Samples'])}"
        elif clu_summary_csv.exists():
            dfc = pd.read_csv(clu_summary_csv)
            jmap = {}
            for jp in glob.glob(str(RESULTS_DIR / fs_code / "clustering" / "*" / "metrics.json")):
                d = json.load(open(jp, encoding="utf-8"))
                jmap[str(d.get("model", "")).lower()] = d
            for _, row in dfc.iterrows():
                mname = str(row["Model"])
                r = _match_row(mname, CLU_ROW_MAP)
                if r is None:
                    continue
                j = jmap.get(mname.lower(), {})
                ncomp = row.get("n_components")
                best_k_ari = row.get("Best_k_ARI")
                best_ari = row.get("Best_ARI")
                is_db = "dbscan" in mname.lower()
                ws[f"B{r}"].value = (
                    f"n_comp={int(ncomp) if pd.notna(ncomp) else '?'}; best sweep ARI={best_ari:.4f} at k={int(best_k_ari)}"
                    if pd.notna(best_ari) and pd.notna(best_k_ari)
                    else f"n_comp={int(ncomp) if pd.notna(ncomp) else '?'}"
                )
                ws[f"C{r}"].value = int(best_k_ari) if (is_db and pd.notna(best_k_ari)) else 10
                _set_num(ws[f"D{r}"], row.get("k10_Silhouette"))
                _set_num(ws[f"E{r}"], row.get("k10_DB"))
                _set_num(ws[f"H{r}"], row.get("k10_ARI"))
                _set_num(ws[f"I{r}"], row.get("k10_NMI"))
                _set_num(ws[f"J{r}"], row.get("k10_Purity"))
                if j.get("runtime_s") is not None:
                    ws[f"K{r}"].value = float(j["runtime_s"])
                ari = row.get("k10_ARI")
                ws[f"M{r}"].value = "Mostly" if (pd.notna(ari) and ari >= 0.48) else ("Partly" if (pd.notna(ari) and ari >= 0.15) else "Weak / No")
                ws[f"O{r}"].value = f"k=10 primary row; best sweep ARI={best_ari:.4f} (k={int(best_k_ari)})" if pd.notna(best_ari) and pd.notna(best_k_ari) else None

    for row_idx, txt in notes.items():
        ws[f"B{row_idx}"].value = txt

    wb.save(out_path)
    if tmp_path and tmp_path.exists():
        tmp_path.unlink()
    print(f"[OK] Saved {out_path.name}")


def main() -> None:
    # Keep a clean untouched copy of blank FS4 template BEFORE modifying FS4
    blank_backup = SUMMARY_DIR / "_blank_template_tmp.xlsx"
    shutil.copy2(SUMMARY_DIR / "FS4 - Analysis Summary.xlsx", blank_backup)

    try:
        # 1. Fix commit f148bbf bug (FS6 currently holds B2/FS5)
        _fix_fs5_from_fs6()

        # 2. Update FS2 & FS3 metadata to proper full names
        _update_fs2_fs3_metadata()

        # 3. FS1 (R. Thilac)
        fs1_details_p = RESULTS_DIR / "FS1" / "tables" / "classification_details.json"
        fs1_details = json.load(open(fs1_details_p, encoding="utf-8")) if fs1_details_p.exists() else {}
        fs1_cls = pd.read_csv(RESULTS_DIR / "FS1" / "tables" / "classification_summary.csv")
        fs1_clu = pd.read_csv(RESULTS_DIR / "FS1" / "tables" / "clustering_metrics.csv")
        best_c1 = fs1_cls.sort_values("Test Accuracy (%)", ascending=False).iloc[0]
        best_k1 = fs1_clu.sort_values("Adjusted Rand Index (ARI)", ascending=False).iloc[0]
        _populate_from_standard_template(
            "FS1",
            "R. Thilac",
            "FS1 (A1) · Raw · 784 flattened pixels",
            "Train: 54,000 (clean); Val: 6,000; Test: 10,000; seed=42. Clustering: 3,000 stratified train subset.",
            {
                37: f"Best FS1 classifier: {best_c1['Model']} ({best_c1['Test Accuracy (%)']:.2f}% test acc, {best_c1['Macro F1']:.4f} macro F1). Best clustering: {best_k1['Algorithm']} (ARI={best_k1['Adjusted Rand Index (ARI)']:.4f}, NMI={best_k1['Normalized Mutual Info (NMI)']:.4f}).",
                38: "Preserving all 784 raw grayscale pixels enables strong classical/neural separation without hand-crafted feature design, while zero-variance border pixels add redundant dimensions.",
                39: "Linear models (LogReg/LDA) train fast with tiny disk footprints, while RBF-SVM and k-NN incur higher inference latency. MLP achieves near-peak accuracy with compact size.",
                40: "Recurring confusion pairs in raw pixel space typically involve structurally overlapping digits (e.g. 4↔9, 3↔5, 7↔9) with subtle stroke endings.",
                41: f"Unsupervised clustering on raw 784D pixels partially separates digit categories (best ARI={best_k1['Adjusted Rand Index (ARI)']:.4f}, NMI={best_k1['Normalized Mutual Info (NMI)']:.4f}); density-based DBSCAN struggles in high dimensions.",
                42: "Serves as the full-information 784D raw baseline for comparing FS4 (784D contour), FS2/FS5 (56D), FS3/FS6 (14D), and Phase 2 spaces (FS7–FS10).",
                43: "No augmentation was applied to FS1 (clean baseline). Clustering used a 3,000-sample subset due to O(N^2) affinity/linkage costs.",
            },
            extra_cls_details=fs1_details,
            template_bytes_path=blank_backup,
        )

        # 4. FS4 (Y.D.S. Perera)
        _populate_from_standard_template(
            "FS4",
            "Y.D.S. Perera",
            "FS4 (B1) · 1 px Binary Contour · 784 flattened pixels (+ 2-D CNN)",
            "Train: 54,000 (clean contour, no aug); Val: 6,000; Test: 10,000; seed=42. Clustering: 3,000 subset, PCA-50 (55.63% var).",
            {
                37: "Best FS4 classifier: 2-D CNN (98.37% test acc, 0.9837 macro F1, 0.9998 ROC-AUC). Best clustering: Agglomerative Ward at k=10 (ARI=0.5091, NMI=0.5973).",
                38: "Binary 1 px contour outlines lose only ~1.24 pp vs. Raw 2-D CNN (98.37% vs 99.61%), showing that at 28x28 resolution boundary geometry carries nearly all discriminative information.",
                39: "2-D CNN checkpoint is just 0.05 MB and predicts 10k images in 0.11 s (CUDA), far faster than k-NN (26.1 s/10k) and more accurate than linear SVM (90.71%).",
                40: "k-NN (39) and linear SVM (57) most frequently confused 4->9. CNN reduced 4->9 to 8 cases (tied with 5->8 and 8->0).",
                41: "Ward hierarchical clustering on PCA-50 contours achieved ARI=0.5091 and NMI=0.5973, clearly outperforming K-means (k=8 selected by silhouette, ARI=0.3485). Some digits (1, 6) formed tight clusters while 4/9 mixed.",
                42: "Compared with raw 784D (FS1), 1 px binary contours confirm the team's Phase 1 finding that raw and contour paths perform similarly at 28x28 resolution.",
                43: "FS4 evaluated 3 classifier families (k-NN, linear SVM, 2-D CNN) and 2 clustering algorithms (K-means, Ward) on a 3k PCA-50 subset.",
            },
            template_bytes_path=blank_backup,
        )

        # 5. FS6 (P.M.S.S. Wijethunga) — uses extracted clustering_details.json
        fs6_clu_details = json.load(open(RESULTS_DIR / "FS6" / "tables" / "clustering_details.json", encoding="utf-8"))
        fs6_clu_override = [
            {
                "Algorithm": row["Model"],
                "Settings": row["Settings"],
                "Clusters": row["Clusters_Reported"],
                "Sil": row["k10_Silhouette"],
                "DB": row["k10_DB"],
                "CH": row["k10_CH"],
                "WCSS": row["k10_WCSS"],
                "ARI": row["k10_ARI"],
                "NMI": row["k10_NMI"],
                "Purity": row["k10_Purity"],
                "Time": row["Fit_Time_s"],
                "Noise": row["Noise_pct"] if "dbscan" in row["Model"].lower() else None,
                "LooksLike": "No" if "dbscan" in row["Model"].lower() else "Partly",
                "Notes": f"N={row['Sample_Size']}; Best sweep ARI={row['Best_ARI']:.4f} at k={row['Best_k_ARI']}" if row.get("Best_ARI") and row.get("Best_k_ARI") else "",
            }
            for row in fs6_clu_details
        ]
        _populate_from_standard_template(
            "FS6",
            "P.M.S.S. Wijethunga",
            "FS6 (B3) · 1 px Binary Contour · 14 concentric ring means",
            "Train: 54,000 (162,000 augmented in classification); Val: 6,000; Test: 10,000; seed=42.",
            {
                37: "Best FS6 classifier: Gradient Boosting (70.92% test acc, 0.7010 macro F1, 0.9508 ROC-AUC). Best k=10 clustering: K-Means (ARI=0.2577, NMI=0.3377, Purity=46.21%).",
                38: "Despite extreme 56x compression (784->14), Gradient Boosting and 1D-CNN (68.89%) outperform raw ring means FS3 (65.76%), likely due to cleaner binary boundary contrast per ring.",
                39: "1D-CNN (68.89%, 1.18 MB, 0.08 s/10k) and MLP (67.18%, 0.45 MB, 0.03 s/10k) are compact and fast, while Random Forest reaches 66.81% at 1,236.6 MB and SVM requires 580 s training.",
                40: "Purely concentric radial means discard angular position along each ring, forcing symmetric/similar-radius digits (2, 3, 5, 6, 8, 9) to collide.",
                41: "At k=10, K-Means achieved ARI=0.2577 (best sweep k=11 reached ARI=0.2709). DBSCAN formed 7 clusters with 66.4% noise (Cand3) or 13 core micro-clusters with 83.5% noise (Cand1, ARI_core=0.5110).",
                42: "FS6 established the core Phase 1 bottleneck: radial symmetry of 14 concentric rings caps accuracy near 71%. This directly motivated Phase 2 directional ring splits (FS7–FS9).",
                43: "Clustering notebooks evaluated K-Means/GMM/Mini-Batch on full 54,000 samples and Agglomerative/Spectral/DBSCAN on 10,000 samples. Naive Bayes was not part of the FS6 run.",
            },
            clu_override=fs6_clu_override,
            template_bytes_path=blank_backup,
        )

        # 6. FS7–FS10 (Collaborative Phase 2)
        p2_meta = [
            (
                "FS7",
                "FS7 · Raw · 28 horizontal half-concentric rings (Top/Bottom)",
                "Top (r<14) and Bottom (r>=14) splits of 14 raw concentric rings = 28 features. Split: 54k/6k/10k, seed=42.",
                {
                    37: "Best FS7 classifier: 1D CNN (87.40% test acc, 0.8713 macro F1, 0.9903 ROC-AUC). Best k=10 clustering: Agglomerative (ARI=0.3133, NMI=0.4261, Purity=50.92%); Spectral had highest NMI (0.4412).",
                    38: "Breaking vertical symmetry (Top vs Bottom) alone jumped peak accuracy from 65.76% (FS3) to 87.40% (+21.64 pp!) with only 28 raw features.",
                    39: "1D CNN (0.21 MB, 0.025 s/10k) and MLP (86.63%, 0.20 MB, 0.021 s/10k) dominate accuracy-per-byte. Random Forest requires 416 MB for 84.06%.",
                    40: "Horizontal splitting distinguishes top-heavy vs bottom-heavy digits (e.g., 6 vs 9, 7 vs 2), but leaves left-right mirror ambiguity intact.",
                    41: "Clustering ARI improved markedly over FS3 (0.224->0.313) and NMI jumped from 0.336 to 0.441 (Spectral). DBSCAN remains weak (ARI=0.0679).",
                    42: "Nearly ties FS8 (vertical split, 87.06%) in classification, while beating FS8 in clustering ARI (0.313 vs 0.258) — vertical polarity separates digits slightly better than horizontal polarity.",
                    43: "Raw-only Phase 2 design intentionally skipped redundant contour extraction after Phase 1 showed minimal raw-vs-contour gaps at 28x28.",
                },
            ),
            (
                "FS8",
                "FS8 · Raw · 28 vertical half-concentric rings (Left/Right)",
                "Left (c<14) and Right (c>=14) splits of 14 raw concentric rings = 28 features. Split: 54k/6k/10k, seed=42.",
                {
                    37: "Best FS8 classifier: 1D CNN (87.06% test acc, 0.8682 macro F1, 0.9881 ROC-AUC). Best k=10 clustering: K-Means (ARI=0.2578, NMI=0.3504); Spectral highest NMI (0.3990).",
                    38: "Left/Right splitting adds +21.30 pp over FS3 (65.76%->87.06%), closely matching FS7 (87.40%) in supervised accuracy, yet lags FS7 in clustering ARI (0.258 vs 0.313).",
                    39: "1D CNN (0.21 MB, 53.3 s train) and MLP (86.28%, 0.20 MB, 44.4 s) outperform heavier SVM (41.2 s/10k) and Random Forest (426.2 MB).",
                    40: "Vertical splitting breaks left-right asymmetry (e.g., 3 vs C-like shapes) but cannot distinguish top-bottom flipped mass (6 vs 9).",
                    41: "K-Means leads k=10 ARI (0.2578) with Purity 46.93%. Spectral achieves higher NMI (0.3990) by following manifold connectivity.",
                    42: "Confirms directional symmetry breaking is the true driver of gain, and that Top/Bottom polarity (FS7) provides slightly stronger natural clustering geometry than Left/Right (FS8).",
                    43: "Combines naturally with FS7 into the 4-quadrant FS9 representation.",
                },
            ),
            (
                "FS9",
                "FS9 · Raw · 56 quadrant concentric rings (TL/TR/BL/BR)",
                "4 quadrants x 14 raw concentric rings = 56 features. Split: 54k/6k/10k, seed=42.",
                {
                    37: "Best FS9 classifier: MLP (95.90% test acc, 0.9586 macro F1, 0.9988 ROC-AUC), narrowly ahead of 1D CNN (95.79%). Best k=10 clustering: K-Means (ARI=0.3655), Spectral highest NMI (0.5623) & Purity (60.98%).",
                    38: "Combining both splits (FS7+FS8 -> FS9, 56D) jumped accuracy +8.50 pp over FS7 (87.40%->95.90%) and beat the same-dimensional FS2 Row+Col Sums (93.96%) by +1.94 pp!",
                    39: "MLP uses only 0.23 MB and 0.034 s/10k to hit 95.90%. Gradient Boosting achieves 95.09% at 6.56 MB. SVM costs 43.3 s/10k and RF costs 333.2 MB.",
                    40: "Quadrant radial profiles preserve both top/bottom and left/right polarity plus radial distance — resolving nearly all major symmetry collisions except fine stroke curvature.",
                    41: "Best handcrafted clustering performance in the entire study: Spectral NMI=0.5623 / Purity=60.98%, Agglomerative best sweep ARI=0.4056 (k=14).",
                    42: "Clear winner among ALL handcrafted compressed feature spaces (FS2, FS3, FS5, FS6, FS7, FS8, FS9) at 14x compression from 784 pixels.",
                    43: "Handcrafted geometry still leaves a ~3.7 pp gap to unreduced 2D CNN (99.61%), motivating learned non-linear latent features (FS10).",
                },
            ),
            (
                "FS10",
                "FS10 · Raw · 24 ordered non-linear Autoencoder + PCA components",
                "Symmetric PyTorch AE (784->512->128->24->128->512->784) fitted on clean 54k train + orthogonal PCA rotation. Split: 54k/6k/10k, seed=42.",
                {
                    37: "Best FS10 classifier: MLP (99.00% test acc, 0.9899 macro F1, 0.9999 ROC-AUC) on just 24 features! Best clustering: Spectral Clustering (k=10, 24 comps: ARI=0.6815, NMI=0.7932, Purity=79.82%).",
                    38: "24 learned features (32.7x compression!) achieve 99.00% supervised accuracy AND transform unsupervised clustering: Spectral NMI leaps to 0.7932 (vs 0.5623 on FS9) and even Gaussian NB jumps to 87.83% thanks to orthogonal PCA decorrelation!",
                    39: "MLP (0.20 MB, 0.023 s/10k) achieves 99.00% — only 0.61 pp behind the full 28x28 2D CNN (99.61%, 3.44 MB). k-NN hits 97.91% and SVM hits 98.39% (2.17 MB).",
                    40: "Only 100 errors out of 10,000 test digits for MLP. The smooth latent manifold separates subtle handwritten variants cleanly.",
                    41: "Remarkable metric divergence: Silhouette-driven component selection chose n_comp=4 for K-Means/Agglomerative/Mini-Batch (capping ARI ~0.29–0.30), whereas Spectral on all 24 components achieved ARI=0.6815, NMI=0.7932, Purity=79.82%, and GMM on 20 components achieved ARI=0.4926 (0.5493 at k=11).",
                    42: "Overall Pareto-optimal feature space of the entire EE5130 project — highest compressed classification accuracy (99.00%) AND highest unsupervised clustering quality (ARI=0.6815, NMI=0.7932) at the second-smallest dimensionality (24D).",
                    43: "Autoencoder was trained on clean 54k train images (zero test leakage). Future work could explore convolutional/variational/contrastive autoencoders to close the remaining 0.61 pp gap to 2D CNN.",
                },
            ),
        ]

        for fs_code, label, split_note, notes in p2_meta:
            _populate_from_standard_template(
                fs_code,
                "All Team Members (Collaborative)",
                label,
                split_note,
                notes,
                template_bytes_path=blank_backup,
            )
    finally:
        if blank_backup.exists():
            blank_backup.unlink()


if __name__ == "__main__":
    main()
