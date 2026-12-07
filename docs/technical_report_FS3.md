# Handwritten Digit Classification and Clustering on MNIST Using Concentric Ring Features

EE5130: Artificial Intelligence and Machine Learning, Mini Project

## Abstract

This study asks how much of the information in an MNIST handwritten digit survives when each 28×28 image is reduced to only 14 numbers: the mean pixel intensity of 14 concentric square rings (feature set A3). Nine supervised classifiers were tuned on a validation set and evaluated once on the standard 10,000-image test set. Five clustering algorithms and DBSCAN were then applied, without labels, to a 10,000-image subsample of the training data. The best classifiers (an MLP, a random forest and gradient boosting) reached 65.8%, 65.6% and 65.5% test accuracy, which cannot be distinguished from one another at this sample size, while linear and simple probabilistic models reached 48.8% to 53.7%. Digits 1, 0 and 7 were recognised well (F1 0.79 to 0.94); digits 2 and 5 were poorest (F1 about 0.4). K-means with ten clusters recovered the digit classes only weakly (ARI 0.21, NMI 0.30), and the five ten-cluster algorithms fell in a narrow band (ARI 0.17 to 0.22), whereas k-means on raw pixels gave ARI 0.36 and NMI 0.48. Density-based clustering labelled most points as noise or merged them into one cluster. Digits that were easy to classify were also the ones that clustered well (Spearman ρ = 0.83 across the ten digits). Augmentation by shifts, scaling, rotation and shear, which was expected to help, lowered validation accuracy by about 2.4 points in the two models tested. The results suggest that the 14-feature representation, rather than the choice of algorithm, is the main limit on performance, although no classifier was trained on pixel features to test this directly.

## 1. Introduction

This project studies two tasks on the MNIST handwritten digit dataset: supervised classification, where digit labels are used for training, and unsupervised clustering, where they are not. Both are run on one deliberately compact image representation, called A3 in the project plan. Each 28×28 image is summarised by the mean pixel intensity in each of 14 concentric square rings, giving 14 numbers per image. This representation keeps how much ink lies at each distance from the image border but discards where along each ring the ink is, so it cannot see orientation or fine shape. It was expected to be the weakest of the planned representations, and its value here is as a minimal baseline that shows what richer representations would need to improve on.

The report asks five questions.

1. How accurately can digits be classified from the 14 ring means, and which model families cope best?
2. Which digits are confused with one another, and what do the examples suggest about why?
3. Do clustering algorithms, run without labels, recover the digit classes in this feature space, and how do the algorithm, the number of clusters and the feature representation affect the answer?
4. Are digits that are easy to classify also the ones that cluster well?
5. How do preprocessing choices (augmentation, the choice of rings, and ring sums versus means) change classifier performance?

Section 2 describes the data, preprocessing and scope. Sections 3 and 4 report the classification and clustering experiments. Sections 5 to 7 give the limitations, discussion and conclusions. All numbers come from the saved result files of the experiments; none are illustrative.

## 2. Data Preprocessing and Scope

### 2.1 Data and partitions

The standard MNIST split was used: 60,000 training and 10,000 test images of digits 0 to 9, each 28×28 pixels with intensities from 0 to 255, supplied as CSV files with the label in the first column. The 60,000 training images were first split, stratified by digit with a fixed seed of 42, into 54,000 training images and 6,000 validation images. This split was made before any augmentation. The test set was used only for the final evaluation of each tuned model; it was never used to fit a transformation, choose features or tune a parameter. Pixel values were divided by 255.

### 2.2 Augmentation

Augmentation was applied to the 54,000 training images only. Each original image was kept and two randomly transformed copies were added, giving 162,000 training rows. Each copy received a random rotation of up to ±10°, a shear of up to ±0.2, scaling between 0.9 and 1.1 and a shift of up to ±2 pixels; with probability 0.3 a mild elastic distortion (α = 8, σ = 4) was added. Flips, large rotations, cut-outs and intensity inversion were excluded because they change digit identity or produce images that do not occur in the test set. Random seeds were fixed, so the augmented set can be regenerated exactly. Validation and test images were never augmented.

&#91;image: stage1\_augmentation.png\]

**Figure 1.** Original training images (top row) and augmented copies (bottom row).&#32;

### 2.3 Ring-mean features (A3)

Each pixel at row r and column c was assigned to ring min(r, c, 27−r, 27−c), giving 14 square rings. Ring 0 is the outer border (108 pixels) and ring 13 is the central 2×2 block (4 pixels); ring size falls by 8 pixels per ring. The feature vector is the mean intensity of each ring. Means were used rather than sums so that rings of very different size are comparable. The feature function has no learned parameters and is identical for training, validation and test images. As expected for centred MNIST digits, the outer rings are nearly blank: the mean intensity of rings 0 to 3 is below 0.03.

&#91;image: stage1\_rings.png\]

**Figure 2.** Ring index of each pixel (left) and mean ring value over the training images (right).

### 2.4 Standardisation and model inputs

A StandardScaler was fitted on the 162,000 training feature rows only and applied to the validation and test features. Logistic regression, k-NN, the SVM, naive Bayes, LDA, the MLP and all clustering methods used the standardised features. The decision tree, random forest and gradient boosting used the unstandardised ring means, because tree-based models are unaffected by per-feature scaling (confirmed in Section 3.4).

### 2.5 Scope

The project plan defines six feature sets (raw or contour images, each as 784 pixels, 56 row and column sums, or 14 ring means) plus a CNN on 2-D images. This report covers one of them only: the raw-image path with 14 ring means (A3). The clustering section additionally includes a PCA reduction of A3 and a raw-pixel reference run with k-means. Pixel-based classifiers, the contour path, the row and column sum features and a CNN were not run, so no claim is made here about how A3 compares with them in classification.

### 2.6 Software and reproducibility

Experiments were run in Google Colab using scikit-learn, with matplotlib for plots and umap-learn for UMAP. The A3 feature file was generated once with seed 42 and reused for all classification and clustering runs. The generation settings and library versions are recorded in config.json (Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6). All tuning logs, selected settings and results are saved as CSV files alongside the code.

## 3. Supervised Classification

### 3.1 Models and protocol

Nine classifiers were trained: logistic regression, k-nearest neighbours (k-NN), an RBF support vector machine (SVM), a decision tree, a random forest, histogram gradient boosting, Gaussian naive Bayes, linear discriminant analysis (LDA) and a multilayer perceptron (MLP). Each was tuned over a small grid (32 configurations in total) by training on a random 30,000-row subset of the training set and scoring accuracy on the validation set. The grids were: logistic regression C ∈ {0.1, 1, 10}; k-NN k ∈ {3, 5, 11, 21}; SVM C ∈ {1, 10} and γ ∈ {scale, 0.1}; decision tree depth ∈ {8, 12, 20, none}; random forest trees ∈ {100, 300} and depth ∈ {none, 20}; gradient boosting iterations ∈ {100, 300} and learning rate ∈ {0.05, 0.1}; naive Bayes variance smoothing ∈ {1e-9, 1e-7, 1e-5}; LDA solver ∈ {svd, lsqr}; MLP hidden layers ∈ {(64), (128, 64)} and L2 penalty ∈ {1e-4, 1e-2}.

The best setting of each model was refitted on the full 162,000-row training set (40,000 randomly chosen rows for the SVM, to limit training time) and evaluated once on the validation set and once on the test set. Models are ranked by validation accuracy. Precision, recall and F1 are macro-averaged (unweighted mean over the ten digits) unless stated as weighted. ROC-AUC is one-vs-rest and macro-averaged; it is not available for the SVM, which was not fitted with probability estimates. Times were measured in Colab; inference time is for the 10,000 test images.

### 3.2 Overall results

**Table 1.** Classification results on A3 features. Test metrics are from a single evaluation of each final model.

| Model | Selected setting | Val. acc. | Test acc. | Macro P | Macro R | Macro F1 | Weighted F1 | ROC-AUC | Train (s) | Infer. (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | (128, 64), α = 1e-4 | 0.654 | 0.658 | 0.644 | 0.651 | 0.643 | 0.649 | 0.934 | 191.4 | 0.08 |
| Random forest | 300 trees, no depth limit | 0.654 | 0.656 | 0.642 | 0.649 | 0.641 | 0.647 | 0.934 | 368.1 | 1.04 |
| Gradient boosting | 300 iterations, rate 0.05 | 0.645 | 0.655 | 0.641 | 0.648 | 0.640 | 0.647 | 0.935 | 84.3 | 3.36 |
| SVM (RBF) | C = 10, γ = scale (40,000 rows) | 0.627 | 0.627 | 0.608 | 0.620 | 0.608 | 0.615 | n/a | 115.1 | 35.94 |
| k-NN | k = 21 | 0.606 | 0.616 | 0.597 | 0.608 | 0.593 | 0.600 | 0.911 | 0.95 | 8.55 |
| Decision tree | depth 12 | 0.585 | 0.582 | 0.566 | 0.574 | 0.565 | 0.572 | 0.882 | 6.53 | 0.003 |
| Logistic regression | C = 0.1 | 0.523 | 0.537 | 0.501 | 0.527 | 0.499 | 0.507 | 0.887 | 8.96 | 0.002 |
| LDA | svd solver | 0.503 | 0.509 | 0.484 | 0.499 | 0.472 | 0.479 | 0.880 | 0.25 | 0.006 |
| Naive Bayes | smoothing 1e-9 | 0.490 | 0.488 | 0.494 | 0.479 | 0.454 | 0.461 | 0.865 | 0.07 | 0.014 |

The MLP, random forest and gradient boosting form the top group at 65.8%, 65.6% and 65.5% test accuracy (macro F1 0.643, 0.641 and 0.640). The 95% binomial interval for an accuracy of about 66% on 10,000 images is ±0.9 points, so the 0.2-point spread inside this group is far below what the test set can resolve, and no ranking among these three is claimed. The SVM (62.7%) and k-NN (61.6%) form a second group, the decision tree reaches 58.2%, and logistic regression, LDA and naive Bayes are lowest (53.7%, 50.9% and 48.8%). Validation and test accuracy agree to within 1.5 points for every model (the test accuracy is higher for six models and lower for three), so there is no sign that tuning overfitted the validation set.

Among the three most accurate models, training time varies about fourfold (84 s to 368 s). At inference the MLP was the fastest of the group (0.08 s for 10,000 images) against 1.04 s for the random forest and 3.36 s for gradient boosting. The SVM (35.9 s) and k-NN (8.6 s) were the slowest at inference and less accurate. The decision tree, logistic regression, LDA and naive Bayes train in under 10 s and predict in milliseconds, but they lose 7.6 to 17.0 points of test accuracy against the best model. The selected values for k-NN (k = 21), the random forest (300 trees), gradient boosting (300 iterations) and the SVM (C = 10) lie at the edge of the grids searched, and logistic regression chose the smallest C, so these models may be under-tuned (Section 5).

&#91;image: confusion\_best\_A3.png\]

**Figure 3.** Test confusion matrix of the MLP.&#32;

### 3.3 Per-digit performance and confusions

**Table 2.** Per-digit test results for the three most accurate models.

| Digit | Test images | MLP precision | MLP recall | MLP F1 | Gradient boosting F1 | Random forest F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 980 | 0.740 | 0.890 | 0.808 | 0.821 | 0.813 |
| 1 | 1135 | 0.921 | 0.964 | 0.942 | 0.938 | 0.943 |
| 2 | 1032 | 0.468 | 0.364 | 0.410 | 0.378 | 0.376 |
| 3 | 1010 | 0.552 | 0.607 | 0.578 | 0.564 | 0.574 |
| 4 | 982 | 0.619 | 0.624 | 0.621 | 0.645 | 0.632 |
| 5 | 892 | 0.543 | 0.360 | 0.433 | 0.375 | 0.404 |
| 6 | 958 | 0.517 | 0.486 | 0.501 | 0.537 | 0.514 |
| 7 | 1028 | 0.823 | 0.774 | 0.798 | 0.795 | 0.794 |
| 8 | 974 | 0.602 | 0.722 | 0.657 | 0.658 | 0.661 |
| 9 | 1009 | 0.655 | 0.716 | 0.684 | 0.688 | 0.696 |

&#91;image: per\_digit\_f1\_A3.png\]

**Figure 4.** Per-digit test F1 for the three most accurate models.&#32;

Digit 1 is recognised best (F1 about 0.94 in all three models), followed by 0 (0.81 to 0.82) and 7 (0.79 to 0.80). Digits 2 and 5 are weakest (F1 0.38 to 0.43): the MLP recognises only 36% of the 2s and 36% of the 5s. Digits 6 (0.50 to 0.54) and 3 (0.56 to 0.58) are also weak. The three models agree on this ordering, and their per-digit F1 values differ by at most 0.06.

The most confused pairs for the MLP (errors in both directions) are 3 and 5 (284 errors), 2 and 3 (251), 3 and 8 (240) and 0 and 2 (226). The errors are asymmetric: 195 fives were predicted as 3 against 89 threes as 5; 166 twos were predicted as 0 against 60 zeros as 2; and 153 twos were predicted as 3 against 98 threes as 2. Pairs such as 6 and 9 or 4 and 9, which the project plan expected to be prominent, were not among the four largest.

&#91;image: misclassified\_examples\_A3.png\]

**Figure 5.** Randomly chosen test images misclassified by the MLP, eight per direction, for the four most confused pairs.

In the examples in Figure 5, most misclassified images are clean, legible digits that a person would read correctly. Several of the 2s read as 0 have a large closed loop at the base, and several of the 0s read as 2 are narrow and slanted. This is a qualitative observation from a small sample. It suggests that the errors come from the information lost in the representation, since ring means cannot separate shapes with a similar radial distribution of ink, rather than from unusual handwriting; this explanation was not tested by changing the features.

### 3.4 Preprocessing ablations

Three ablations were run on the validation set only, with each variant trained once, so that the test set played no part in these decisions.

**Table 3.** Validation accuracy under preprocessing variants (single runs).

| Experiment | Variant | Model | Val. acc. |
| --- | --- | --- | --- |
| Augmentation | Originals only (54,000 rows) | Gradient boosting | 0.670 |
| Augmentation | Originals + 2 copies (162,000 rows) | Gradient boosting | 0.645 |
| Augmentation | Originals only (54,000 rows) | k-NN | 0.629 |
| Augmentation | Originals + 2 copies (162,000 rows) | k-NN | 0.606 |
| Ring subset | All 14 rings | Gradient boosting | 0.645 |
| Ring subset | Rings 4 to 13 only | Gradient boosting | 0.618 |
| Ring subset | All 14 rings | k-NN | 0.606 |
| Ring subset | Rings 4 to 13 only | k-NN | 0.565 |
| Means vs sums | Means, unscaled | Decision tree | 0.5848 |
| Means vs sums | Sums, unscaled | Decision tree | 0.5848 |
| Means vs sums | Means, standardised | Decision tree | 0.5847 |
| Means vs sums | Sums, standardised | Decision tree | 0.5847 |
| Means vs sums | Means, unscaled | k-NN | 0.562 |
| Means vs sums | Sums, unscaled | k-NN | 0.599 |
| Means vs sums | Means, standardised | k-NN | 0.606 |
| Means vs sums | Sums, standardised | k-NN | 0.606 |

**Augmentation lowered accuracy.** Training on the augmented set cost 2.4 points for gradient boosting (0.670 to 0.645) and 2.4 points for k-NN (0.629 to 0.606), even though it contained three times as many rows. The 95% interval for a single accuracy on 6,000 images is about ±1.2 points, but both models moved by the same amount in the same direction. A possible explanation, not tested here, is that the rings are one pixel wide, so a shift of up to 2 pixels or a rescaling moves ink across ring boundaries and changes the features far more than it changes how the digit looks; the augmented rows then lie away from the centred validation and test images. Augmenting with rotation only would test this. The classifiers in Table 1 were trained with augmentation, so they may be about two points weaker than they could be; this was not re-run for all models.

**Dropping the outer rings lowered accuracy.** Removing rings 0 to 3, which are almost blank on average, cost 2.8 points for gradient boosting and 4.1 points for k-NN. The project plan expected little loss, so the occasional ink that reaches the outer rings is informative. Why was not investigated.

**Means versus sums.** The decision tree gave the same accuracy for means and sums, with or without standardisation (differences of one image in 6,000), as expected because a tree compares values within one feature. For k-NN the choice mattered without standardisation (0.562 for means, 0.599 for sums), but after standardisation both gave 0.606, so standardising removes the choice.

## 4. Unsupervised Clustering

### 4.1 Setup

Clustering used the standardised A3 features of the 54,000 original (non-augmented) training images. To keep spectral and agglomerative clustering tractable and to compare every method on identical data, one random subsample of 10,000 images (seed 42) was used for all experiments in this section. Digit labels were never used to fit a clustering model. They were used afterwards to compute external measures (adjusted Rand index, ARI; normalised mutual information, NMI; homogeneity, completeness and V-measure) and to interpret clusters. Internal measures were the silhouette score (computed on a 5,000-point sample), the Davies–Bouldin index (lower is better), the Calinski–Harabasz index (higher is better) and the within-cluster sum of squares (WCSS). For DBSCAN, noise points were left out of the internal measures and counted as one extra group in the external ones.

### 4.2 Choosing the number of clusters

**Table 4.** K-means (and GMM BIC) for k = 2 to 15 on the 10,000-image subsample.

| k | WCSS | Silhouette | Davies–Bouldin | Calinski–Harabasz | GMM BIC | ARI | NMI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 91,311 | 0.256 | 1.677 | 2,977 | −26,139 | 0.049 | 0.114 |
| 3 | 75,277 | 0.216 | 1.582 | 2,870 | −105,643 | 0.125 | 0.213 |
| 4 | 64,030 | 0.222 | 1.412 | 2,834 | −119,340 | 0.149 | 0.231 |
| 5 | 58,471 | 0.215 | 1.455 | 2,565 | −129,504 | 0.181 | 0.270 |
| 6 | 54,304 | 0.203 | 1.459 | 2,363 | −132,582 | 0.211 | 0.287 |
| 7 | 51,265 | 0.198 | 1.480 | 2,184 | −145,615 | 0.204 | 0.281 |
| 8 | 48,615 | 0.196 | 1.488 | 2,052 | −167,254 | 0.219 | 0.300 |
| 9 | 46,156 | 0.185 | 1.450 | 1,957 | −171,314 | 0.204 | 0.296 |
| 10 | 44,109 | 0.185 | 1.416 | 1,872 | −165,592 | 0.208 | 0.298 |
| 11 | 42,645 | 0.182 | 1.463 | 1,777 | −178,893 | 0.209 | 0.302 |
| 12 | 41,328 | 0.180 | 1.507 | 1,695 | −177,200 | 0.215 | 0.305 |
| 13 | 40,080 | 0.176 | 1.509 | 1,628 | −174,611 | 0.212 | 0.305 |
| 14 | 39,094 | 0.172 | 1.517 | 1,560 | −174,084 | 0.208 | 0.308 |
| 15 | 38,058 | 0.161 | 1.476 | 1,507 | −173,720 | 0.192 | 0.304 |

&#91;image: clustering\_k\_selection\_A3.png\]

**Figure 6.** Cluster-validity measures against k.&#32;

No criterion singles out k = 10. WCSS falls smoothly with no sharp elbow. Silhouette and Calinski–Harabasz are highest at k = 2 and fall steadily. Davies–Bouldin is lowest at k = 4 (1.412), with k = 10 close behind (1.416), and the GMM BIC is lowest at k = 11. Against the labels, ARI rises from 0.05 at k = 2 to about 0.21 at k = 6 and then stays between 0.19 and 0.22 up to k = 15, while NMI creeps up from 0.11 to 0.31. The remaining experiments use k = 10, the number of digit classes, as the project guideline suggests, but the internal evidence does not show ten natural groups in A3.

### 4.3 Comparison of methods

**Table 5.** Clustering methods at k = 10 on the same 10,000 images (agglomerative clustering uses Ward linkage; spectral clustering uses a 15-nearest-neighbour affinity).

| Method | Silhouette | Davies–Bouldin | Calinski–Harabasz | ARI | NMI | Homogeneity | Completeness | V-measure | Fit time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K-means | 0.186 | 1.416 | 1,872 | 0.207 | 0.297 | 0.294 | 0.301 | 0.297 | 0.47 |
| Mini-batch k-means | 0.177 | 1.575 | 1,797 | 0.209 | 0.288 | 0.284 | 0.292 | 0.288 | 0.08 |
| GMM (full covariance) | 0.012 | 2.576 | 646 | 0.188 | 0.335 | 0.307 | 0.369 | 0.335 | 7.8 |
| Agglomerative | 0.113 | 1.720 | 1,404 | 0.224 | 0.329 | 0.326 | 0.333 | 0.329 | 8.2 |
| Spectral | 0.086 | 1.717 | 1,321 | 0.167 | 0.336 | 0.315 | 0.361 | 0.336 | 23.8 |

All five methods recover the digits only weakly: ARI 0.17 to 0.22 and NMI 0.29 to 0.34. The ranking depends on the measure. K-means and mini-batch k-means win on every internal measure, as expected since those measures favour compact, round clusters. Yet the GMM and spectral clustering have the highest NMI (0.335 and 0.336), agglomerative clustering has the highest ARI (0.224), and spectral clustering has the lowest ARI (0.167). The GMM silhouette near zero (0.012) indicates heavily overlapping components, but this does not make its labelling worse by the external measures.

Five repeats with seeds 42 to 46 show that k-means is very stable (ARI 0.2064 ± 0.0005, NMI 0.2966 ± 0.0005) and the GMM nearly so (ARI 0.191 ± 0.003, NMI 0.340 ± 0.005), while mini-batch k-means is much less stable (ARI 0.203 ± 0.023, ranging from 0.164 to 0.226). ARI differences of a few hundredths between k-means, mini-batch k-means and agglomerative clustering should therefore not be over-interpreted. Spectral and agglomerative clustering were run once each.

**Table 6.** DBSCAN (minimum 15 points per neighbourhood) at six values of eps, taken as percentiles of the 15th-nearest-neighbour distance.

| eps (percentile) | Clusters | Noise points (share) | Silhouette (non-noise) | ARI | NMI |
| --- | --- | --- | --- | --- | --- |
| 0.687 (10th) | 1 | 8,807 (88.1%) | n/a | 0.045 | 0.203 |
| 0.973 (20th) | 5 | 6,311 (63.1%) | −0.019 | 0.056 | 0.151 |
| 1.068 (30th) | 8 | 4,664 (46.6%) | 0.058 | 0.045 | 0.098 |
| 1.218 (50th) | 4 | 2,513 (25.1%) | 0.159 | 0.014 | 0.045 |
| 1.386 (70th) | 2 | 1,187 (11.9%) | 0.218 | 0.004 | 0.026 |
| 1.739 (90th) | 1 | 266 (2.7%) | n/a | 0.000 | 0.006 |

DBSCAN found no digit-like structure at any scale. Following the guideline, the outcomes are reported as they came out and no setting was forced to give ten clusters. A small eps labels most points as noise (88% at eps = 0.687, leaving one cluster), a large eps merges nearly everything into one cluster, and the intermediate settings give 2 to 8 clusters with ARI never above 0.056. The two-cluster solution has a silhouette of 0.218, higher than any ten-cluster method, yet its ARI is 0.004, which shows that a good internal score does not mean a meaningful clustering. The completeness of 0.74 at the smallest eps is an artefact of counting 88% noise as one group. This behaviour is consistent with a continuous, overlapping cloud of points without the density gaps that DBSCAN relies on.

### 4.4 Effect of the feature representation

**Table 7.** K-means with k = 10 on the same 10,000 images in different feature spaces.

| Representation | Dimensions | ARI | NMI | V-measure | Silhouette | Fit time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| A3 ring means (standardised) | 14 | 0.207 | 0.297 | 0.297 | 0.186 | 0.46 |
| A3 reduced by PCA | 2 | 0.137 | 0.222 | 0.222 | 0.349 | 0.28 |
| A3 reduced by PCA | 3 | 0.204 | 0.292 | 0.292 | 0.271 | 0.26 |
| A3 reduced by PCA | 5 | 0.200 | 0.288 | 0.288 | 0.218 | 0.38 |
| A3 reduced by PCA | 8 | 0.207 | 0.297 | 0.297 | 0.197 | 0.39 |
| Raw pixels (reference) | 784 | 0.355 | 0.484 | 0.484 | 0.056 | 12.58 |
| Raw pixels reduced by PCA (reference) | 50 | 0.356 | 0.484 | 0.484 | 0.081 | 0.67 |

PCA of the standardised ring means to three or more components gives almost the same ARI and NMI as the full 14 dimensions, so the 14 features are highly redundant. Two components lose clearly (ARI 0.137) yet give the highest silhouette (0.349), another case where an internal measure points the wrong way. Internal measures are not comparable between spaces of different dimension, so only the external measures should be compared across rows. Raw pixels with the same algorithm raise ARI from 0.207 to 0.355 (about 1.7 times) and NMI from 0.297 to 0.484, and PCA to 50 components matches 784 pixels at about 5% of the fit time (0.67 s against 12.6 s). Changing the representation moves ARI by 0.15, far more than the choice among the five algorithms at k = 10 (a range of 0.06).

### 4.5 Cluster structure and visualisation

&#91;image: clustering\_sizes\_contingency\_A3.png\]

**Figure 7.** K-means cluster sizes (left) and cluster-versus-digit counts (right).

&#91;image: clustering\_projections\_A3.png\]

**Figure 8.** PCA, t-SNE and UMAP views of 5,000 images, coloured by k-means cluster (top) and by true digit (bottom).&#32;

&#91;image: clustering\_cluster\_images\_A3.png\]

**Figure 9.** Example images per k-means cluster: the six closest to the cluster centre (left) and six random members (right).&#32;

The k-means clusters range from 538 to 1,500 images. Overall purity (the share of images that belong to their cluster's majority digit) is 0.43, against about 0.12 expected for random clusters of these sizes. Three clusters are fairly clean: cluster 2 (538 images, 91% zeros), cluster 5 (1,500 images, 64% ones) and cluster 6 (857 images, 68% sevens). The other seven clusters have purity between 26% and 45%. The share of each digit that falls in its single best cluster is 85.5% for digit 1, 55% for 7, 51% for 0, 46% for 3, 39% for 8, 33% for 4, 29% for 9, 27% for 2, 26% for 5 and 22% for 6. The digits 5 and 6 are not the majority digit of any cluster, while 0 and 8 are each the majority of two. The mixed clusters group digits with similar ink distributions: clusters 0 and 8 each combine fours, nines, sevens and sixes (cluster 0 holds 335 fours, 261 nines and 228 sevens; cluster 8 holds 302 nines, 268 fours and 207 sixes), and cluster 3 holds 475 threes together with 227 fives and 171 twos.

In the PCA, t-SNE and UMAP views, the digit 1 forms a compact region, zeros lie towards one side, and sevens (with some nines) form a small separate island, while the remaining digits overlap heavily and no ten well-separated groups appear. This agrees with the numerical results, but two-dimensional projections distort distances and neighbourhoods and are not proof of the structure in the 14-dimensional space. The example images agree with the table: the zero and one clusters contain very consistent shapes, whereas the mixed clusters contain visibly different digits.

### 4.6 Relation to the classification results

Across the ten digits, the share of a digit's images that fall in its best k-means cluster is strongly rank-correlated with the mean test F1 of the three most accurate classifiers (Spearman ρ = 0.83, p = 0.003, calculated from the saved result files). Digit 1 is highest on both scales, and digits 2 and 5 are among the lowest on both. The correlation rests on ten points and compares clustering of training images with classification of test images, so it is descriptive. Digit 6 does not follow the trend closely: its clustering share is the lowest (0.22), but its F1 (0.52) is eighth of ten digits.

## 5. Limitations

- **One representation only.** Only A3 was studied. No pixel-based classifier, contour path, row and column sums or CNN was run, so the statement that the representation limits classification accuracy rests on indirect evidence (the plateau across model families and the clustering comparison with raw pixels).
- **Augmentation protocol.** The classifiers in Table 1 were trained with augmentation, which the ablations found harmful. The ablation used single runs, the validation set only and two models, and it confounds the transformations with a threefold increase in training rows. The main classifiers were not re-run on the original images alone.
- **No repeated classifier runs.** Each classifier was trained once with a fixed seed, no paired significance test was run, and differences below about one point cannot be resolved. A learning-curve experiment was started but its results were not saved and are not reported.
- **Tuning breadth.** The grids were small, several best settings lie at the grid edge, and tuning used a 30,000-row subset. The SVM was trained on 40,000 rows and has no ROC-AUC, so its result may understate what the model could achieve.
- **Clustering subsample and settings.** All clustering used one random subsample of 10,000 images, so stability across subsamples was not tested. Spectral and agglomerative clustering were run once. DBSCAN used one minimum-points value and six eps values. The GMM used full covariances with three initialisations. Silhouette was computed on a 5,000-point sample. The raw-pixel reference used k-means only.
- **External measures with noise.** DBSCAN noise points were counted as one group in the external measures, which affects homogeneity and completeness.
- **Timings.** Times come from single runs on shared Colab hardware and are indicative only.
- **Qualitative error analysis.** The description of misclassified digits is based on eight examples per direction. Explanations of why digits are confused or why augmentation hurt are hypotheses and were not tested by changing the features or the transformations.
- **Environment.** The library versions in config.json record the feature-generation environment; Colab environments change over time.

## 6. Discussion

**The representation is the main limit.** Three very different model families (a neural network, a bagged tree ensemble and boosted trees) all stop at 65.5% to 65.8%. The clustering algorithms fall in a narrow band of ARI, and moving from ring means to raw pixels roughly doubles the agreement with the digit labels. Together these results suggest that the 14 ring means discard information the digits need, which agrees with the expectation in the project plan. The classification part of this conclusion is an inference: no classifier was trained on pixel features here, so the size of the loss for classification was not measured.

**Which digits are lost.** Digit 1, a thin stroke with little ink near the border, and digit 0, a closed ring, have distinctive radial ink profiles and score best in both classification and clustering. Digits 2, 3, 5 and 8 place similar amounts of ink at similar distances from the border; they are confused with one another by the classifiers and share clusters in the k-means solution. Because a ring mean ignores where along the ring the ink lies, this is consistent with the confusions observed, but it was not tested by changing the features. The agreement between the two tasks (ρ = 0.83) suggests that the difficulty lies in the features, since a supervised model with labels does not escape it.

**Accuracy against cost.** The three most accurate models are interchangeable in accuracy, so the choice depends on cost. Gradient boosting trains fastest of the three, the MLP predicts fastest, and the random forest is the most expensive to train. The SVM and k-NN are slower at inference and less accurate. The cheap models (decision tree, logistic regression, LDA, naive Bayes) train and predict almost instantly but lose 7.6 to 17.0 points, and the weakest are the ones with the simplest assumptions (linear boundaries or independent Gaussian features), which suggests the class boundaries in ring-mean space are strongly non-linear.

**Preprocessing results that contradicted the plan.** The plan predicted that augmentation would matter little and that the outer rings would carry little information. Augmentation lowered validation accuracy by about 2.4 points, and removing the outer rings lowered it by 2.8 to 4.1 points. Both results come from single runs of two models, so they should be confirmed with repeats before being treated as firm. The means-versus-sums result matched the expectation that scale does not matter once the features are standardised or a tree is used.

**Internal and external measures disagree.** Silhouette favoured two PCA components (0.349) although they gave the worst ARI (0.137), and favoured a two-cluster DBSCAN result (0.218) with an ARI of 0.004. K-means won on internal measures, while the GMM and spectral clustering won on NMI, and agglomerative clustering on ARI. Internal scores therefore describe cluster geometry, not agreement with the digit classes, and neither kind of measure was sufficient alone.

**What clustering can and cannot do here.** Without labels, only the digits 0, 1 and 7 form recognisable clusters; the rest are mixed, and no setting of DBSCAN gave digit-like groups. Clustering could not substitute for supervised learning on this representation, but its failures resemble those of the classifiers.

## 7. Conclusion

On the 14 ring-mean features, the best classifiers (MLP, random forest, gradient boosting) reached about 65.5% to 65.8% test accuracy and cannot be ranked against one another, simple linear and probabilistic models reached 48.8% to 53.7%, and digits 2, 5, 6 and 3 were the hardest, with 3/5, 2/3, 3/8 and 0/2 the most confused pairs. Clustering without labels recovered digit classes weakly (ARI 0.17 to 0.22 for five algorithms at k = 10), DBSCAN found no digit-like structure, and no internal criterion identified ten clusters. Using raw pixels improved clustering agreement much more (ARI 0.36) than changing the algorithm. The digits that were easy to classify were also the ones that clustered well. Augmentation and removal of the outer rings both lowered validation accuracy, contrary to the plan.



The main limit appears to be the representation. The most useful next experiments are: re-running the classifiers on the original images without augmentation and with rotation-only augmentation; training classifiers on the 784-pixel and 56-feature representations and the contour path to measure what A3 loses; adding a CNN; repeating the classifier and clustering runs over seeds and subsamples with error bars and a paired test; widening the tuning grids; and trying richer compact features such as gradient orientations, which keep the shape information that ring means discard.
