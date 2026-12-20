
import pandas as pd
import joblib

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

regression_model = joblib.load(
    BASE_DIR / "final_regression_model.pkl"
)

classification_model = joblib.load(
    BASE_DIR / "final_classification_model.pkl"
)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Student Academic Performance Prediction API",
    description="Predict student marks, Pass/Fail and academic risk.",
    version="1.0.0"
)


# --------------------------------------------------
# INPUT SCHEMA
# --------------------------------------------------

class StudentInput(BaseModel):
    age: int
    gender: str
    department: str
    learning_mode: str
    study_hours_per_day: float
    attendance_percentage: float
    assignment_marks: float
    quiz_average_marks: float
    midterm_marks: float


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def generate_prediction(student: StudentInput):

    df = pd.DataFrame([student.model_dump()])

    # Predict overall marks
    predicted_marks = regression_model.predict(df)[0]

    # Predict Pass / Fail
    predicted_result = str(
        classification_model.predict(df)[0]
    )

    # Calculate failure probability
    probabilities = classification_model.predict_proba(df)[0]

    classes = [
        str(c).strip().lower()
        for c in classification_model.classes_
    ]

    fail_index = classes.index("fail")

    fail_probability = float(probabilities[fail_index])

    # Risk calculation
    if fail_probability >= 0.70:
        risk = "High Risk"
    elif fail_probability >= 0.30:
        risk = "Medium Risk"
    else:
        risk = "Low Risk"

    # Recommendations
    recommendations = []

    if student.attendance_percentage < 75:
        recommendations.append("Improve class attendance.")

    if student.study_hours_per_day < 2:
        recommendations.append("Increase daily study hours.")

    if student.assignment_marks < 60:
        recommendations.append("Focus on assignment preparation.")

    if student.quiz_average_marks < 60:
        recommendations.append("Practice quizzes regularly.")

    if student.midterm_marks < 60:
        recommendations.append("Revise midterm topics.")

    if not recommendations:
        recommendations.append(
            "Maintain your current study routine."
        )

    return {
        "predicted_marks": round(float(predicted_marks), 2),
        "predicted_result": predicted_result,
        "fail_probability": round(fail_probability * 100, 2),
        "risk_level": risk,
        "recommendations": recommendations
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Student Performance API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": True
    }


# --------------------------------------------------
# SINGLE STUDENT PREDICTION
# --------------------------------------------------

@app.post("/predict")
def predict_student(student: StudentInput):

    try:
        return generate_prediction(student)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# BULK STUDENT PREDICTION
# --------------------------------------------------

@app.post("/predict/batch")
def predict_batch(students: list[StudentInput]):

    if not students:
        raise HTTPException(
            status_code=400,
            detail="No student data provided."
        )

    try:
        results = [
            generate_prediction(student)
            for student in students
        ]

        return {
            "total_students": len(results),
            "results": results
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
