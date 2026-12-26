# B1: contour-pixel features

EE5130 handwritten-digit classification and clustering using 784 binary contour pixels.

The [project notebook](B1_MNIST_Project.ipynb) contains the complete code, recorded tables and figures, and analysis. [experiment.py](experiment.py) provides the same end-to-end computation as a Python program. The completed [report](../../results/b1/B1_report.md) summarises the findings.

## Recorded experiment

The shared MNIST data were split into 54,000 training, 6,000 validation and 10,000 test images with seed 42. Contours use threshold 100 and 3x3 erosion. No augmentation or fitted scaler was used.

| Model | Val Accuracy (%) | Test Accuracy (%) | Macro F1 |
| --- | --- | --- | --- |
| k-Nearest Neighbours (k-NN) | 94.0667 | 93.9400 | 0.9390 |
| Support Vector Machine (SVM, linear) | 90.2167 | 90.7100 | 0.9056 |
| Convolutional Neural Network (CNN) | 98.3333 | 98.3700 | 0.9837 |

Classification covers distance-weighted k-NN, linear SVM and CNN. Clustering covers K-means and Ward hierarchical clustering on a common 3,000-image training subset with 50 PCA components. Parameters were selected using validation accuracy for classifiers and silhouette for clustering; digit labels were used after clustering for external evaluation.

## Reproduction

From the team repository root, with its scientific Python dependencies installed:

```bash
python -m src.b1.experiment
```

The program obtains the MNIST CSVs through the repository's existing Git LFS setup when needed, fits the models and writes B1 outputs. The notebook exposes each stage separately. Re-execution may produce different stochastic results or timings from the recorded run.

## Files

- `src/b1/`: project notebook, Python program and package file.
- `results/b1/tables/`: recorded metrics and parameter/epoch logs.
- `results/b1/figures/`: recorded diagnostic figures.
- `results/b1/B1_report.md`: completed analysis and conclusions.
- `results/b1/experiment_metadata.json`: data, software and evaluation protocol.
- `results/b1/provenance/original_run_manifest.json`: original full-run configuration.

Binary model checkpoints, feature arrays and raw datasets are not part of this contribution. The original completed-run archive remains the source of the preserved measurements. The two team aggregation inputs are `results/b1/tables/classification_summary.csv` and `results/b1/tables/clustering_metrics.csv`.
