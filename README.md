# num-classify — EE5130 MNIST Feature-Space Study

Comparative study of **supervised classification** and **unsupervised clustering** across **10 engineered and learned feature spaces** (`FS1`–`FS10`) on the handwritten digit **MNIST** dataset (60,000 train / 10,000 test; strict anti-leakage 54,000 / 6,000 / 10,000 split, `seed=42`).

- **Course:** EE5130 — Artificial Intelligence and Machine Learning (University of Peradeniya)
- **Repository:** https://github.com/Sasindu99-ai/num-classify
- **Final Technical Report:** [`docs/EE5130_Final_Report.docx`](docs/EE5130_Final_Report.docx)

---

## Team & Work Distribution

| Reg. No. | Name | Phase 1 Ownership (FS1–FS6) | Phase 2 (FS7–FS10) |
| :--- | :--- | :--- | :--- |
| `E/22/395` | R. Thilac | **FS1** — Raw 784 Flattened Pixels | Collaborative |
| `E/22/282` | L.R.Y. Perera | **FS2** — Raw 56 Row+Column Sums (+ 2D Raw CNN) | Collaborative |
| `E/22/370` | P.M.A. Senevirathna | **FS3** — Raw 14 Concentric Ring Means | Collaborative |
| `E/22/285` | Y.D.S. Perera | **FS4** — Contour 784 Flattened Pixels (+ 2D Contour CNN) | Collaborative |
| `E/22/446` | W.D.M.G.D.C. Wijewardhane | **FS5** — Contour 56 Row+Column Sums | Collaborative |
| `E/22/445` | P.M.S.S. Wijethunga | **FS6** — Contour 14 Concentric Ring Means | Collaborative |

---

## Feature Spaces (`FS1`–`FS10`)

| ID | Path | Representation | Dim | Phase | Legacy Alias |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **FS1** | Raw Grayscale | Flattened Pixels | 784 | Phase 1 | `a1` |
| **FS2** | Raw Grayscale | Row + Column Sums (+ 2D CNN baseline) | 56 | Phase 1 | `a2` |
| **FS3** | Raw Grayscale | Concentric Ring Means | 14 | Phase 1 | `a3` |
| **FS4** | 1 px Binary Contour | Flattened Contour Pixels (+ 2D CNN baseline) | 784 | Phase 1 | `b1` |
| **FS5** | 1 px Binary Contour | Contour Row + Column Sums | 56 | Phase 1 | `b2` |
| **FS6** | 1 px Binary Contour | Contour Concentric Ring Means | 14 | Phase 1 | `b3` |
| **FS7** | Raw Grayscale | Horizontal Half-Concentric Rings (Top/Bottom) | 28 | Phase 2 | — |
| **FS8** | Raw Grayscale | Vertical Half-Concentric Rings (Left/Right) | 28 | Phase 2 | — |
| **FS9** | Raw Grayscale | Quadrant Concentric Rings (TL/TR/BL/BR) | 56 | Phase 2 | — |
| **FS10** | Raw Grayscale | Deep Autoencoder + Orthogonal PCA Latent | 24 | Phase 2 | — |

---

## Repository Structure

```text
num-classify/
├── data/
│   ├── raw/                  # Official MNIST CSVs (mnist_train.csv, mnist_test.csv)
│   ├── processed/            # Clean stratified 54k/6k/10k splits (clean_partitions.npz)
│   └── features/             # Extracted feature matrices per representation
├── src/
│   ├── common/               # Shared seeding, paths, data loading & anti-leakage split
│   ├── FS1/ ... FS10/        # Feature extraction, classification & clustering modules
│   ├── report_tools/         # Summary Excel builder, cross-FS figure & DOCX report scripts
│   └── compare_all.py        # Unified FS1-FS10 master leaderboard generator
├── results/
│   ├── FS1/ ... FS10/        # Tables, confusion matrices, projections & diagnostics per FS
│   └── master_tables/        # Unified leaderboards, report_metrics.json & cross-FS figures
├── summary/                  # FS1 - Analysis Summary.xlsx ... FS10 - Analysis Summary.xlsx
├── plans/                    # Implementation and report generation plans
├── docs/                     # Assignment specs, per-FS reports & EE5130_Final_Report.docx
├── pyproject.toml            # Python >=3.12 dependencies (managed with uv)
└── README.md
```

---

## Quickstart & Reproduction

```powershell
# 1. Install dependencies (Python >= 3.12)
uv sync

# 2. Generate shared stratified 54k / 6k / 10k splits
.\.venv\Scripts\python.exe -m src.common.data_loading

# 3. Run FS1 pipeline (example)
.\.venv\Scripts\python.exe -m src.FS1.pipeline

# 4. Run cross-FS comparator (updates results/master_tables/)
.\.venv\Scripts\python.exe -m src.compare_all

# 5. Rebuild Excel summaries, cross-FS figures, and final Word report
.\.venv\Scripts\python.exe src/report_tools/update_excel_summaries.py
.\.venv\Scripts\python.exe src/report_tools/build_report_assets.py
.\.venv\Scripts\python.exe src/report_tools/generate_report.py
```

---

## License

MIT License — see [LICENSE](LICENSE).
