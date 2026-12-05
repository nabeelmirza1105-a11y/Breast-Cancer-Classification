import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Load the dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 2. Explore the dataset
print(X.head())
print("Dataset shape:", X.shape)
print("Missing values:", X.isnull().sum().sum())

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Preprocessing and model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 5. Train the model
model.fit(X_train, y_train)

# 6. Make predictions
predictions = model.predict(X_test)

# 7. Evaluate the model
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(
    y_test, predictions,
    target_names=data.target_names
))

# 8. Visualize results
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=data.target_names
)

plt.savefig("confusion_matrix.png")

# 9. Save the trained model
joblib.dump(model, "model.pkl")

plt.show()