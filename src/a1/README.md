
# A1 - RAW 784 MNIST Representation

**Contributor:** Thilac Ramesh

## Representation

- Input: 28 x 28 grayscale images
- Features: 784 raw pixel values
- Training samples: 54,000
- Validation samples: 6,000
- Testing samples: 10,000
- Random seed: 42

## Classification

- Logistic Regression
- Linear Discriminant Analysis
- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- K-Nearest Neighbours
- Support Vector Machine
- Gradient Boosting
- Multilayer Perceptron

## Clustering

- K-Means
- Mini-Batch K-Means
- Agglomerative Clustering
- Spectral Clustering
- Gaussian Mixture Model
- DBSCAN

Clustering uses 3,000 stratified training samples.

## Execution

python -m src.a1.pipeline

## Evaluation

Models are selected using validation accuracy.
Only the selected classifier is evaluated on the test set.

## Outputs

- Classification summary
- Clustering metrics
- Confusion matrix
- Model comparison
- Best classification model
