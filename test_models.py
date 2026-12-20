
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Load regression model
regression_model = joblib.load(
    BASE_DIR / "final_regression_model.pkl"
)

# Load classification model
classification_model = joblib.load(
    BASE_DIR / "final_classification_model.pkl"
)

print("Regression Model Loaded Successfully!")
print("Classification Model Loaded Successfully!")

print("\nRegression Model:")
print(regression_model)

print("\nClassification Model:")
print(classification_model)

print("\nClassification Classes:")
print(classification_model.classes_)
