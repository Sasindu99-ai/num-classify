# Handwritten digit recognition using contour-pixel features

**EE5130 · Feature set B1**

This experiment represents each MNIST digit by its binary contour pixels. It compares k-nearest neighbours, a linear support vector machine and a convolutional neural network for classification, followed by K-means and Ward hierarchical clustering without digit labels.

The CNN obtained 98.37% test accuracy, compared with 93.94% for k-NN and 90.71% for the linear SVM. Hierarchical clustering agreed more closely with the digit classes, although K-means obtained the higher silhouette score.

Tables and figures retain the recorded experiment outputs. The code below presents the corresponding data preparation, training, selection and evaluation stages.

## 1. Experimental setup

The standard 60,000-image MNIST training set was divided into 54,000 training and 6,000 validation images using a stratified split with seed 42. The official 10,000-image test set was kept separate. Learned model parameters were fitted on training data, and validation accuracy determined classifier settings before final testing.

The representation was held fixed throughout: 784 binary contour pixels for classical models and the same contours in two-dimensional form for CNN. No augmentation or fitted feature scaler was used.

| Partition | Images |
| --- | --- |
| Training | 54000 |
| Validation | 6000 |
| Test | 10000 |

## 2. Contour extraction and feature representation

Each normalised image was thresholded at an original intensity of 100. A 3×3 minimum filter eroded the binary foreground, and subtracting the eroded mask produced its boundary. This follows the team's existing contour procedure.

$$\text{Contour} = \text{Binary foreground} - \text{Eroded foreground}$$
$$C = B - \operatorname{erode}_{3\times3}(B)$$

The resulting 28×28 map contains only zero and one. Flattening in row-major order gives 784 features. These values need no further division by 255. The process retains boundary positions but removes grayscale intensities and the filled stroke interiors.

![Original and contour examples](figures/01_original_and_contour.png)

## 3. Classifier selection

k-NN and linear SVM parameters were compared on the same stratified 8,000-image training subset and all 6,000 validation images. The selected setting for each method was then fitted on all 54,000 training images. CNN candidates used all 54,000 training images.

The test set was not involved in either search. Classical search scores and the validation scores after refitting are reported separately.

### 3.1 k-nearest neighbours

The distance-weighted k-NN search compared three, five and seven neighbours. Three neighbours gave the highest validation accuracy on the tuning cohort. Refitting this setting on the full training partition increased validation accuracy from 89.983% to 94.067% in the recorded run.

### 3.2 Linear support vector machine

The SVM used a linear one-versus-rest decision function with squared hinge loss. The search compared C values of 0.1, 1 and 10. C=0.1 performed best, indicating that stronger regularisation was preferable among these settings. After the full-data refit, validation accuracy was 90.217%. No RBF-kernel result is claimed in this experiment.

### 3.3 Convolutional neural network

The CNN applied two 3×3 convolutional layers, each followed by ReLU and 2×2 max pooling. Flattening, dropout and a ten-output linear layer formed the classifier. Cross-entropy loss received raw class scores and integer labels; Softmax was applied only when prediction probabilities were needed.

Adam was used with batch size 128. Four configurations compared filter counts, dropout and learning rate. Each trial ran for at most 12 epochs, with patience three. Checkpoints were ranked by validation accuracy and then by lower validation loss when accuracy tied.

| Trial | Filters | Dropout | Learning rate | Best epoch | Validation accuracy (%) |
| --- | --- | --- | --- | --- | --- |
| 1 | [16, 32] | 0.3000 | 0.0010 | 10 | 98.3333 |
| 2 | [32, 64] | 0.3000 | 0.0010 | 5 | 98.2333 |
| 3 | [32, 64] | 0.5000 | 0.0010 | 5 | 98.2667 |
| 4 | [32, 64] | 0.5000 | 0.0003 | 11 | 98.3167 |

![CNN learning curves](figures/04_cnn_learning_curves.png)

The 16/32-filter network gave the highest validation accuracy, 98.333%, and its epoch-10 checkpoint was retained. The larger 32/64-filter alternatives did not improve this result. The difference from the second-ranked trial was only one validation image, so the search does not establish a general advantage for the smaller architecture.

Trials 2 and 3 stopped after eight epochs and restored their epoch-five checkpoints. In trial 1, validation accuracy at epoch 12 was below its epoch-10 value despite continued improvement in the training loss. The retained checkpoint therefore matters more than the last epoch. Training curves include dropout, whereas validation runs with dropout disabled.

## 4. Validation comparison and final evaluation

The CNN was selected as the preferred model family using validation accuracy. All three classifiers, with their settings fixed, were then evaluated on the same 10,000 test images. Precision, recall and F1 are macro-averaged unless otherwise stated.

Training accuracy is a diagnostic on 2,000 training images, rather than a second validation result. k-NN includes stored examples in these queries, making its 100% diagnostic particularly optimistic.

| Model | Val Accuracy (%) | Test Accuracy (%) | Macro Precision | Macro Recall | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| k-Nearest Neighbours (k-NN) | 94.0667 | 93.9400 | 0.9413 | 0.9386 | 0.9390 |
| Support Vector Machine (SVM, linear) | 90.2167 | 90.7100 | 0.9060 | 0.9056 | 0.9056 |
| Convolutional Neural Network (CNN) | 98.3333 | 98.3700 | 0.9838 | 0.9836 | 0.9837 |

The CNN correctly classified 9,837 test images and made 163 errors. k-NN made 606 errors and the linear SVM made 929. The CNN also had the highest macro F1-score, 0.9837, so its accuracy advantage was not confined to the more frequent digit classes.

### 4.1 Error analysis

The most frequent k-NN and SVM error was digit 4 predicted as 9: 39 and 57 cases respectively. The CNN reduced this error to eight cases. Its largest directed error counts were tied: 4→9, 5→8 and 8→0 each occurred eight times.

Digit 8 had the lowest CNN F1-score, 0.9744, while digit 6 had the highest, 0.9916. Similar boundary shapes are a plausible explanation for some errors, but the confusion matrix alone cannot establish their cause.

![CNN confusion matrix](figures/10_cnn_test_confusion_matrix.png)

![Selected classifier errors](figures/12_selected_model_errors.png)

### 4.2 Computational cost

k-NN was inexpensive to fit because fitting mainly stores the training examples. Its prediction cost was much larger: 2,611.55 ms per 1,000 test images, compared with 6.33 ms for linear SVM and 11.37 ms for CNN in the recorded batch measurements.

The CNN ran on CUDA and the classical methods on CPU. These are implementation-specific measurements, not hardware-neutral speed rankings. Serialized file sizes also differ from peak memory use: joblib compression was used for classical models, whereas CNN size refers to its saved checkpoint.

The CNN's selected-trial time includes the epochs completed in that trial. Its search time already includes the selected trial; it must not be added again as if it were a separate refit. Classical search time and final refit time are separate.

| Model | Train Time (s) | Tuning Time (s) | Inference Latency (ms/1k) | Model Size (MB) |
| --- | --- | --- | --- | --- |
| k-Nearest Neighbours (k-NN) | 0.019 | 7.066 | 2611.552 | 5.152 |
| Support Vector Machine (SVM, linear) | 11.826 | 5.806 | 6.330 | 0.051 |
| Convolutional Neural Network (CNN) | 17.989 | 67.031 | 11.369 | 0.052 |

## 5. Unsupervised clustering

A random subset of 3,000 training images was used for both clustering methods. PCA reduced the 784 binary coordinates to 50 components, explaining 55.63% of variance in this subset. The transformation and all clustering fits used features only.

K-means and Ward hierarchical clustering were compared at K=8, 10 and 12. Each method selected its cluster count using silhouette score before digit labels were revealed for external evaluation. Silhouette used a reproducible 2,000-image sample; the other reported internal measures used the full clustering subset.

| Algorithm | Clusters | Silhouette Score | Adjusted Rand Index (ARI) | Normalized Mutual Info (NMI) |
| --- | --- | --- | --- | --- |
| K-means | 8 | 0.0813 | 0.3485 | 0.4674 |
| Hierarchical (Ward) | 10 | 0.0565 | 0.5091 | 0.5973 |

K-means selected eight clusters, with silhouette 0.0813. Ward selected ten clusters, with silhouette 0.0565. The external scores gave a different ranking: Ward reached ARI 0.5091 and NMI 0.5973, compared with 0.3485 and 0.4674 for the selected K-means result.

At the common K=10 setting, Ward also had higher ARI and NMI than K-means. The difference is therefore not explained only by the selected cluster counts. However, these are results for one subset and one representation, not a general ranking of the algorithms.

K-means at K=12 had higher ARI than its K=8 result but a lower silhouette. K=8 remained the selected configuration because the selection criterion was fixed before external evaluation. Compact groups in PCA space need not match digit categories.

### 5.1 Cluster composition

The contingency tables count actual digits within clusters; the diagonal has no automatic classification meaning. In the eight-cluster K-means result, cluster 2 contained 193 sevens, 128 nines and 103 fours. This group combined several digit categories.

Ward produced some more concentrated groups. Cluster 3 contained 232 sixes out of 242 images, and cluster 8 contained 331 ones out of 363. Other groups remained mixed: cluster 6 contained 181 nines and 157 fours. Even with ten clusters, the result was not a one-to-one recovery of the ten digit classes.

![K-means cluster composition](figures/05_kmeans_K8_contingency.png)

![Ward cluster composition](figures/05_hierarchical_K10_contingency.png)

### 5.2 Projections, representative images and hierarchy

The projections show the first two of the 50 PCA components used for clustering. They are useful for inspection but do not preserve every distance in the fitted feature space. Digit colours are shown only for interpretation after fitting.

Representative contour images show variation within the selected groups. The Ward dendrogram displays the final 20 merged groups, rather than all 3,000 individual leaves.

![Ward dendrogram](figures/08_hierarchical_dendrogram.png)

## 6. Discussion and limitations

The contour representation retained enough spatial information for the CNN to reach 98.37% test accuracy. The linear SVM was faster at prediction but less accurate. k-NN gave an intermediate accuracy while incurring the highest inference cost. These comparisons hold for the recorded settings and execution environment.

Increasing the CNN's filter counts did not improve the validation result. The best and second-best candidates differed by only one validation image. Repeated seeds or additional validation evidence would be needed before treating that small difference as reliable.

Classification and clustering answered different questions. Supervised models could use digit labels to learn class boundaries. Clustering instead grouped contour features by similarity, so it sometimes joined different digits with related structures. Ward recovered digit categories more closely than K-means here, despite its weaker silhouette.

The experiment used a fixed threshold, one data split, three classifier families and two clustering methods. There was no augmentation, nonlinear SVM comparison or cross-representation classification test. Binary contours discard intensity and filled-stroke information; comparison with raw pixels would be needed to measure that trade-off directly.

Clustering used a 3,000-image subset and PCA retained 55.63% of its variance. Its scores describe this subset and transformed space. They do not demonstrate that the same structures would appear on all training images. Hardware differences, checkpoint formats and the timing boundaries also limit direct efficiency comparisons.

## 7. Conclusion

The CNN was the strongest classifier in the B1 experiment, with 98.37% test accuracy and macro F1 of 0.9837. A small two-convolution architecture was sufficient for this result; the tested larger variants did not improve validation accuracy.

Ward hierarchical clustering produced the closer match to digit labels, with ARI 0.5091 and NMI 0.5973. Its mixed clusters show that geometric similarity of digit boundaries does not fully recover the supervised classes. The classification results and clustering results therefore support different conclusions about the same feature representation.

## Reproducibility

The recorded run used repository commit `390c18c4ad6b6ed8415fc8bfcdb37bd535f0343a` and seed 42. The package versions below are those saved with that run. CNN training used CUDA; the GPU model was not recorded. Stochastic training and changes in software or hardware can change a re-execution's measurements.

| Package | Recorded version |
| --- | --- |
| Python | 3.13.16 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scipy | 1.16.3 |
| scikit-learn | 1.6.1 |
| Pillow | 13.0.0 |
| torch | 2.14.1+cu130 |

## References

- EE5130 Mini Project Guideline: comparative supervised classification and unsupervised clustering using MNIST.
- [Team repository and integration plan](https://github.com/Sasindu99-ai/num-classify/tree/390c18c4ad6b6ed8415fc8bfcdb37bd535f0343a).
- [Shared data split](https://github.com/Sasindu99-ai/num-classify/blob/390c18c4ad6b6ed8415fc8bfcdb37bd535f0343a/src/common/data_loading.py) and [contour extraction](https://github.com/Sasindu99-ai/num-classify/blob/390c18c4ad6b6ed8415fc8bfcdb37bd535f0343a/src/b2/contours.py).
- [scikit-learn documentation](https://scikit-learn.org/stable/): nearest neighbours, LinearSVC, PCA, K-means and evaluation measures.
- [PyTorch cross-entropy loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
- [SciPy hierarchical clustering](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html).
