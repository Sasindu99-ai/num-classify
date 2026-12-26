# FS1 (A1) — Raw 784 Flattened Pixels Representation

**Contributor:** E/22/395 — R. Thilac

## Representation

- Input: 28 × 28 raw grayscale images (scaled to `[0, 1]`)
- Features: 784 flattened pixel intensities (no dimensionality reduction)
- Training samples: 54,000 (clean, unaugmented)
- Validation samples: 6,000
- Testing samples: 10,000
- Random seed: 42

## Classification (9 Models)

- Logistic Regression
- Linear Discriminant Analysis
- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- k-Nearest Neighbours (k-NN)
- Support Vector Machine (RBF)
- Gradient Boosting (HistGBDT)
- Multilayer Perceptron (MLP)

## Clustering (6 Algorithms)

- K-Means
- Mini-Batch K-Means
- Agglomerative (Ward)
- Spectral Clustering
- Gaussian Mixture Model (GMM)
- DBSCAN

Clustering uses 3,000 stratified training samples without digit labels during fitting.

## Execution

```bash
python -m src.FS1.pipeline
```

## Outputs

- `results/FS1/tables/classification_summary.csv` & `classification_details.json`
- `results/FS1/tables/clustering_metrics.csv`
- `results/FS1/figures/`: confusion matrices, model comparison, pixel variance map, clustering PCA 2D, contingency heatmap, clustering comparison
