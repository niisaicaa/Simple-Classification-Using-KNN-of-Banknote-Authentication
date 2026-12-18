# Banknote Authentication Using K-Nearest Neighbors (KNN)

A university course project that applies the **K-Nearest Neighbors (KNN)** algorithm to classify banknote samples using numerical features extracted from banknote images.

## Project Overview

This project explores a supervised machine learning approach to the Banknote Authentication dataset from the **UCI Machine Learning Repository**. The implementation uses four numerical features derived from wavelet-transformed banknote images and a KNN classifier with Euclidean distance.

The workflow includes data inspection, duplicate removal, outlier filtering with the Interquartile Range (IQR), feature standardization, model training, and evaluation using a classification report, a confusion matrix, and stratified 10-fold cross-validation.

> **Project scope:** This repository contains an educational implementation of a KNN classification workflow. It is not a production-grade banknote verification system.

## Dataset

**Source:** [UCI Machine Learning Repository – Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication)  
**Dataset DOI:** [10.24432/C55P57](https://doi.org/10.24432/C55P57)  
**Dataset creator:** Volker Lohweg  
**Dataset license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The dataset contains **1,372 instances** and **four continuous input features**. The features were extracted from grayscale images of genuine and forged banknote-like specimens using a Wavelet Transform. The dataset also provides an integer class label. The UCI dataset page reports no missing values.

### Features

| Feature | Description |
|---|---|
| `Variance` | Variance of the wavelet-transformed image |
| `Skewness` | Skewness of the wavelet-transformed image |
| `Curtosis` | Curtosis of the wavelet-transformed image |
| `Entropy` | Entropy of the image |
| `Class` | Integer target label |

The code reads the original text file as a comma-separated file without a header and assigns these column names. The class values are kept as the dataset's integer labels; this project code does not define a separate label-to-description mapping.

## Methodology

The implementation in `knn.py` follows these steps:

1. **Load the dataset** – Read `data_banknote_authentication.txt` with Pandas and assign feature and target column names.
2. **Inspect the data** – Display sample records, check missing values, and visualize the feature distributions with boxplots.
3. **Remove duplicate records** – Identify and remove duplicated rows.
4. **Detect and filter outliers** – Calculate the first quartile (Q1), third quartile (Q3), and interquartile range (IQR) for the four numerical features. A row is removed if at least one feature falls outside `Q1 - 1.0 × IQR` or `Q3 + 1.0 × IQR`.
5. **Explore feature relationships** – Use a pair plot, colored by the class label, to inspect relationships among the remaining features.
6. **Standardize the features** – Apply `StandardScaler` to the four input features.
7. **Split the data** – Use `train_test_split` with a 90% training split and a 10% test split, with `random_state=42`.
8. **Choose k** – Set the number of neighbors using the rule of thumb `k = floor(sqrt(n))`, where `n` is the number of training samples.
9. **Train the classifier** – Fit `KNeighborsClassifier` using Euclidean distance.
10. **Evaluate the model** – Generate a classification report and confusion matrix for the hold-out test set. The code also runs stratified 10-fold cross-validation and reports the fold accuracies, their mean, and standard deviation.

## Model Configuration

| Component | Configuration in `knn.py` |
|---|---|
| Algorithm | K-Nearest Neighbors (KNN) |
| Distance metric | Euclidean (`metric="euclidean"`) |
| Number of neighbors | `floor(sqrt(n_train))` |
| Feature scaling | `StandardScaler` |
| Training split | 90% |
| Test split | 10% |
| Train/test random state | `42` |
| Cross-validation | Stratified 10-fold |
| Cross-validation scoring | Accuracy |

## Evaluation

The program produces the following evaluation outputs when it is run:

- **Classification report:** precision, recall, F1-score, and support for each class.
- **Confusion matrix:** a heatmap comparing actual and predicted class labels.
- **Cross-validation scores:** accuracy for each of the 10 folds, along with the mean and standard deviation.

The numerical results are generated at runtime. They are not hard-coded in this README because no execution output or saved evaluation report is included with the submitted script.

## Repository Structure

A simple repository layout for this project is:

```text
Banknote-Authentication-KNN/
├── knn.py
├── data_banknote_authentication.txt
└── README.md
```

Make sure the dataset file is placed in the same directory as `knn.py`, or update the file path in the script.

## Requirements

The project uses the following Python libraries:

- NumPy
- Pandas
- scikit-learn
- Matplotlib
- Seaborn

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### 3. Add the dataset

Download `data_banknote_authentication.txt` from the [UCI dataset page](https://archive.ics.uci.edu/dataset/267/banknote+authentication) and place it in the project directory alongside `knn.py`.

### 4. Run the program

```bash
python knn.py
```

The script prints data inspection details, classification metrics, and cross-validation results. It also displays boxplots, a pair plot, and a confusion-matrix heatmap.

## Notes and Potential Improvements

This README documents the current implementation. A few methodological improvements should be considered before interpreting the reported evaluation scores as an unbiased estimate of generalization performance:

- **Prevent preprocessing data leakage:** In the current script, `StandardScaler` is fitted to the full cleaned dataset before the train/test split. The scaler should instead be fitted only on the training data, then used to transform the test data. For cross-validation, scaling should be placed inside a scikit-learn `Pipeline` so each fold fits its own scaler using only that fold's training partition.
- **Keep the hold-out test set separate:** The current cross-validation call uses the full standardized dataset, including records assigned to the hold-out test set. For a cleaner evaluation design, perform cross-validation only on the training data and reserve the test set for final evaluation.
- **Use stratification in the hold-out split:** Consider `stratify=y` in `train_test_split` so the class proportions are maintained in both partitions.
- **Validate the outlier rule:** The script uses an IQR multiplier of `1.0` and removes a row if any feature is outside its bounds. This is the implementation's chosen filtering rule; compare it with alternative thresholds and assess whether removing these observations is appropriate for the classification task.
- **Tune k systematically:** The square-root rule is used as a heuristic. A parameter search with cross-validation can compare multiple `k` values and distance settings.

These points are documented as limitations and possible next steps; they are not changes already implemented in `knn.py`.

## Dataset Citation

Lohweg, V. (2012). *Banknote Authentication* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55P57.

Please retain the dataset attribution and comply with the CC BY 4.0 license when redistributing or adapting the dataset.
