
# ML-02-Clustering

EEG Clustering is a Python project that uses K-Means to group EEG signals based on brain activity. It includes data loading, signal filtering, feature extraction, clustering, performance evaluation, and parameter tuning. The results are saved as .csv files and displayed using graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [Bonn EEG Dataset (Kaggle)](https://www.kaggle.com/datasets/quands/eeg-dataset) |
| Segments | 500 single-channel EEG segments, 100 per set |
| Segment length | 23.6 s, 4,097 points, sampled at 173.61 Hz |
| Sets (folder) | A (Z) healthy, eyes open · B (O) healthy, eyes closed · C (N) interictal, epileptogenic zone · D (F) interictal, opposite hemisphere · E (S) ictal (seizure) |
| Preprocessing | Butterworth low-pass filter 40 Hz |
| Features | 18 features: std, min, max, range, skewness, kurtosis, line length, zero crossing + log and relative band power (delta, theta, alpha, beta, gamma, Welch PSD) |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm | K-Means, n_init=10, random_state=42 |
| Models | k = 5 (Set A–E) and k = 2 (seizure vs non-seizure) |
| Choosing k | Elbow method (inertia) + silhouette score, k = 2–10 |
| Visualization | PCA to 2D (PC1 + PC2 explain 70.0% of the variance) |