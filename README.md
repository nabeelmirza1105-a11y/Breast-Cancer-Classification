# Breast Cancer Prediction Using Logistic Regression

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![License](https://img.shields.io/badge/Purpose-Educational-green)

A machine learning classifier that predicts whether a breast tumor is **benign** or **malignant** from 30 numerical features, using the Breast Cancer Wisconsin dataset.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Outputs](#outputs)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)
- [Author](#author)

## Overview

The project trains a Logistic Regression model inside a Scikit-learn `Pipeline` (StandardScaler + Logistic Regression), evaluates it on a held-out test set, and exports both a confusion matrix and the trained model.

**Key features**

- End-to-end workflow: load, explore, preprocess, train, evaluate, save
- Leak-free preprocessing: the scaler is fitted on training data only
- Evaluation with accuracy, precision, recall, F1-score, and confusion matrix
- Trained pipeline persisted with Joblib for reuse

## Dataset

Built-in Breast Cancer Wisconsin (Diagnostic) dataset from Scikit-learn. Features are computed from digitized images of breast mass samples.

| Property | Value |
|---|---|
| Samples | 569 |
| Features | 30 (numerical) |
| Task | Binary classification |
| Missing values | None |

**Class encoding**

| Label | Class |
|---|---|
| 0 | Malignant |
| 1 | Benign |

Class names are read programmatically from `data.target_names`.

## Methodology

| Step | Description |
|---|---|
| 1. Load | Import the dataset from Scikit-learn |
| 2. Explore | Inspect first rows, shape, and missing values |
| 3. Split | 80% training, 20% testing |
| 4. Preprocess | Standardize features with StandardScaler (mean 0, std 1) |
| 5. Train | Fit Logistic Regression on the training set |
| 6. Predict | Classify the test set |
| 7. Evaluate | Accuracy, classification report, confusion matrix |
| 8. Save | Export the pipeline as `model.pkl` |

**Why this setup**

- **Logistic Regression:** a strong, interpretable baseline for binary classification.
- **StandardScaler:** features have very different scales, and scaling helps the solver converge and perform better.
- **Pipeline:** bundles preprocessing and model, and prevents data leakage.

## Evaluation Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Share of all predictions that are correct |
| Precision | Of predicted positives, how many are truly positive |
| Recall | Of actual positives, how many were found |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Per-class breakdown of correct and incorrect predictions |

Results may vary if the split, random seed, or model parameters change.

## Outputs

| File | Description |
|---|---|
| `confusion_matrix.png` | Confusion matrix of test predictions |
| `model.pkl` | Saved trained pipeline |

Both files are generated when the script runs.

## Getting Started

**Prerequisites:** Python 3.8 or higher

```bash
# 1. Clone the repository
git clone https://github.com/your-username/breast-cancer-prediction.git
cd breast-cancer-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python train.py
```

**Load the saved model**

```python
import joblib

model = joblib.load("model.pkl")
prediction = model.predict(X_new)  # X_new: array of shape (n_samples, 30)
```

## Project Structure

```text
Breast-Cancer-Prediction/
├── train.py
├── model.pkl
├── confusion_matrix.png
├── README.md
└── requirements.txt
```

## Future Improvements

- Web app with Flask or Streamlit for manual tumor measurement input
- Comparison against other classifiers (Random Forest, SVM, KNN)
- Cross-validation and hyperparameter tuning
- Extended visualization (ROC curve, feature importance)

## Disclaimer

This project is for educational and machine learning practice only. It is not a medical tool and must not be used for diagnosis or to replace professional medical advice.

## Future Improvements

- Experiment with additional classification algorithms.
- Improve model evaluation and performance.
- Explore hyperparameter tuning.

## Author

**Nabeel Mirza**
BS Artificial Intelligence, SZABIST Islamabad
