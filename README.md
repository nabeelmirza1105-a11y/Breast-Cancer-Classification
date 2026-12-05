# Breast Cancer Prediction Using Logistic Regression

## Project Overview

This project uses Machine Learning to predict whether a breast tumor is **Benign (Non-Cancerous)** or **Malignant (Cancerous)** using the Breast Cancer Wisconsin dataset available in Scikit-learn.

A Logistic Regression classification algorithm is used to train the model and make predictions. StandardScaler is applied to standardize the dataset before training.

The model's performance is evaluated using accuracy, a classification report, and a confusion matrix.

## Objectives

- Load and explore the Breast Cancer Wisconsin dataset.
- Perform data preprocessing using StandardScaler.
- Split the dataset into training and testing sets.
- Train a Logistic Regression model.
- Predict tumor classifications using test data.
- Evaluate model performance.
- Visualize results using a confusion matrix.
- Save the trained model using Joblib.

## Technologies and Libraries

The following Python libraries are used:

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data handling and exploration |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning and model evaluation |
| Joblib | Saving the trained model |

## Dataset Information

This project uses the built-in Breast Cancer Wisconsin dataset from Scikit-learn.

**Dataset details:**
- Total samples: 569
- Total features: 30
- Classification type: Binary Classification
- Target classes: Benign and Malignant

The dataset contains numerical features calculated from digitized images of breast mass samples.

### Target Classes

- **Benign (0):** Non-cancerous tumor.
- **Malignant (1):** Cancerous tumor.

Note: Scikit-learn's original target encoding is 0 = Malignant and 1 = Benign. The displayed class names are handled automatically using `data.target_names`.

## Project Workflow

The project follows these steps:

1. **Load Dataset:** Load the Breast Cancer Wisconsin dataset using Scikit-learn.
2. **Explore Dataset:** Display the first five records, dataset dimensions, and missing values.
3. **Split Dataset:** Divide the data into 80% training and 20% testing sets.
4. **Preprocessing:** Apply StandardScaler to standardize numerical features.
5. **Model Creation:** Create a Logistic Regression classification model.
6. **Model Training:** Train the model using the training dataset.
7. **Prediction:** Predict tumor classifications using testing data.
8. **Evaluation:** Calculate accuracy and generate a classification report.
9. **Visualization:** Generate and save a confusion matrix.
10. **Model Saving:** Save the trained model as `model.pkl` using Joblib.

## Machine Learning Algorithm

### Logistic Regression

Logistic Regression is a supervised Machine Learning algorithm used for classification problems.

In this project, it predicts whether a tumor is benign or malignant based on the 30 input features.

### StandardScaler

StandardScaler is used to standardize the dataset so that features have approximately:

- Mean = 0
- Standard Deviation = 1

This helps Logistic Regression perform more effectively when features have different numerical scales.

### Pipeline

Scikit-learn's Pipeline combines preprocessing and model training into one workflow.

It contains:
- StandardScaler
- Logistic Regression

This also ensures that the scaler is fitted only on the training data, helping prevent data leakage.

## Model Evaluation

The trained model is evaluated using the following metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many positive predictions are actually positive.
- **Recall:** Measures how many actual positive cases are correctly identified.
- **F1-Score:** Represents the balance between precision and recall.
- **Confusion Matrix:** Shows correct and incorrect predictions for each class.

## Project Outputs

After running the program, two important output files are generated:

| File | Description |
|---|---|
| `confusion_matrix.png` | Visualization of model predictions |
| `model.pkl` | Saved trained Machine Learning pipeline |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/breast-cancer-prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd breast-cancer-prediction
```

### 3. Install Required Libraries

```bash
pip install pandas matplotlib scikit-learn joblib
```

### 4. Run the Project

```bash
python main.py
```

Note: Replace `main.py` with your actual Python filename if it is different.

## Expected Output

The program displays:

- First five rows of the dataset.
- Dataset shape.
- Number of missing values.
- Model accuracy.
- Classification report.

It also generates a confusion matrix image and saves the trained model.

**Actual accuracy may vary if the dataset, model parameters, or train-test split are changed.**

## Project Structure

```text
Breast-Cancer-Prediction/
│
├── train.py
├── model.pkl
├── confusion_matrix.png
├── README.md
└── requirements.txt
```

The `model.pkl` and `confusion_matrix.png` files are generated after running the program.

## Future Improvements

- Build a web application using Flask or Streamlit.
- Allow users to enter tumor measurements manually.
- Display predictions through a simple user interface.
- Compare Logistic Regression with other classification algorithms.
- Improve model evaluation and visualization.

## Disclaimer

This project is developed for educational and Machine Learning practice purposes only.

It is not intended to provide medical diagnoses or replace professional medical advice.

## Author

**Nabeel Mirza**

Machine Learning Project

