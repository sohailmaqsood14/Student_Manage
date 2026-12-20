import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Academic Performance System",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------------------------------
# MODEL INPUT FEATURES
# These must match the columns used when training the models.
# ---------------------------------------------------------
FEATURE_COLUMNS = [
    "age",
    "gender",
    "department",
    "learning_mode",
    "study_hours_per_day",
    "attendance_percentage",
    "assignment_marks",
    "quiz_average_marks",
    "midterm_marks",
]

NUMERIC_COLUMNS = [
    "age",
    "study_hours_per_day",
    "attendance_percentage",
    "assignment_marks",
    "quiz_average_marks",
    "midterm_marks",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "department",
    "learning_mode",
]

# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if "analysis_df" not in st.session_state:
    st.session_state.analysis_df = None

if "single_prediction" not in st.session_state:
    st.session_state.single_prediction = None

if "single_student_data" not in st.session_state:
    st.session_state.single_student_data = None


# ---------------------------------------------------------
# LOAD TRAINED MODELS AND RUN PREDICTIONS LOCALLY
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    base_dir = Path(__file__).resolve().parent
    regression_path = base_dir / "final_regression_model.pkl"
    classification_path = base_dir / "final_classification_model.pkl"

    if not regression_path.exists() or not classification_path.exists():
        raise FileNotFoundError(
            "Model files are missing. Add final_regression_model.pkl and "
            "final_classification_model.pkl beside app.py in your GitHub repository."
        )

    regression = joblib.load(regression_path)
    classification = joblib.load(classification_path)
    return regression, classification


def generate_prediction(student_data, regression_model, classification_model):
    student_df = pd.DataFrame([student_data], columns=FEATURE_COLUMNS)

    predicted_marks = float(regression_model.predict(student_df)[0])
    predicted_result = str(classification_model.predict(student_df)[0])
    probabilities = classification_model.predict_proba(student_df)[0]
    class_names = [str(label).strip().lower() for label in classification_model.classes_]

    if "fail" not in class_names:
        raise ValueError("The classification model does not contain a 'Fail' class.")

    fail_probability = float(probabilities[class_names.index("fail")])

    if fail_probability >= 0.70:
        risk_level = "High Risk"
    elif fail_probability >= 0.30:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    recommendations = []
    if float(student_data["attendance_percentage"]) < 75:
        recommendations.append("Improve class attendance.")
    if float(student_data["study_hours_per_day"]) < 2:
        recommendations.append("Increase daily study hours.")
    if float(student_data["assignment_marks"]) < 60:
        recommendations.append("Focus on assignment preparation.")
    if float(student_data["quiz_average_marks"]) < 60:
        recommendations.append("Practice quizzes regularly.")
    if float(student_data["midterm_marks"]) < 60:
        recommendations.append("Revise midterm topics.")
    if not recommendations:
        recommendations.append("Maintain your current study routine.")

    return {
        "predicted_marks": round(predicted_marks, 2),
        "predicted_result": predicted_result,
        "fail_probability": round(fail_probability * 100, 2),
        "risk_level": risk_level,
        "recommendations": recommendations,
    }


def predict_batch(records, regression_model, classification_model):
    if not records:
        return []
    batch_df = pd.DataFrame(records, columns=FEATURE_COLUMNS)
    predicted_marks = regression_model.predict(batch_df)
    predicted_results = classification_model.predict(batch_df)
    probabilities = classification_model.predict_proba(batch_df)
    class_names = [str(label).strip().lower() for label in classification_model.classes_]

    if "fail" not in class_names:
        raise ValueError("The classification model does not contain a 'Fail' class.")

    fail_index = class_names.index("fail")
    output = []
    for i, record in enumerate(records):
        fail_probability = float(probabilities[i][fail_index])
        if fail_probability >= 0.70:
            risk_level = "High Risk"
        elif fail_probability >= 0.30:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        recommendations = []
        if float(record["attendance_percentage"]) < 75:
            recommendations.append("Improve class attendance.")
        if float(record["study_hours_per_day"]) < 2:
            recommendations.append("Increase daily study hours.")
        if float(record["assignment_marks"]) < 60:
            recommendations.append("Focus on assignment preparation.")
        if float(record["quiz_average_marks"]) < 60:
            recommendations.append("Practice quizzes regularly.")
        if float(record["midterm_marks"]) < 60:
            recommendations.append("Revise midterm topics.")
        if not recommendations:
            recommendations.append("Maintain your current study routine.")

        output.append({
            "predicted_marks": round(float(predicted_marks[i]), 2),
            "predicted_result": str(predicted_results[i]),
            "fail_probability": round(fail_probability * 100, 2),
            "risk_level": risk_level,
            "recommendations": recommendations,
        })
    return output


def validate_student_data(df):
    missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_columns:
        return False, f"Missing required columns: {', '.join(missing_columns)}"

    if df[FEATURE_COLUMNS].isnull().any().any():
        null_columns = df[FEATURE_COLUMNS].columns[
            df[FEATURE_COLUMNS].isnull().any()
        ].tolist()
        return False, (
            "Missing values found in model input columns: "
            + ", ".join(null_columns)
            + ". Please clean these values before prediction."
        )

    try:
        for col in NUMERIC_COLUMNS:
            pd.to_numeric(df[col], errors="raise")
    except (ValueError, TypeError):
        return False, "One or more numeric columns contain non-numeric values."

    return True, "Data is valid."


def prepare_api_records(df):
    records = df[FEATURE_COLUMNS].copy()

    for col in NUMERIC_COLUMNS:
        records[col] = pd.to_numeric(records[col], errors="raise")

    # Convert NumPy scalar values to ordinary Python values for JSON.
    return records.to_dict(orient="records")


def make_download_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
st.sidebar.title("🎓 Student Performance")
st.sidebar.caption("Academic Performance Prediction & Recommendation System")


page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Predict Performance",
        "Student Analysis",
        "Risk Analysis",
        "Recommendations",
        "About Model",
    ],
)

st.sidebar.divider()
st.sidebar.caption("ML models run directly in Streamlit Cloud. No separate API or tunnel is required.")


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":
    st.title("🎓 Student Academic Performance Dashboard")
    st.write(
        "Upload a student CSV file to explore its existing academic records. "
        "For model predictions, use the Student Analysis page."
    )

    uploaded_file = st.file_uploader(
        "Upload student dataset (CSV)",
        type=["csv"],
        key="dashboard_csv"
    )

    if uploaded_file is not None:
        try:
            source_df = pd.read_csv(uploaded_file)

            st.subheader("Dataset Overview")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Students", f"{len(source_df):,}")
            c2.metric("Total Columns", len(source_df.columns))
            c3.metric(
                "Missing Values",
                int(source_df.isnull().sum().sum())
            )

            st.subheader("Dataset Preview")
            st.dataframe(source_df.head(20), use_container_width=True)

            if "result" in source_df.columns:
                counts = (
                    source_df["result"]
                    .astype(str)
                    .str.strip()
                    .str.title()
                    .value_counts()
                    .rename_axis("Result")
                    .reset_index(name="Students")
                )

                left, right = st.columns(2)
                with left:
                    st.subheader("Existing Pass/Fail Distribution")
                    fig = px.pie(
                        counts,
                        names="Result",
                        values="Students",
                        hole=0.45
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with right:
                    st.subheader("Existing Result Counts")
                    st.dataframe(counts, use_container_width=True)
            else:
                st.info(
                    "This file has no 'result' column. "
                    "Existing Pass/Fail statistics cannot be shown. "
                    "Use Student Analysis to generate model predictions."
                )

            if "department" in source_df.columns:
                st.subheader("Students by Department")
                department_counts = (
                    source_df["department"]
                    .astype(str)
                    .value_counts()
                    .rename_axis("Department")
                    .reset_index(name="Students")
                )
                fig = px.bar(
                    department_counts,
                    x="Department",
                    y="Students",
                    text="Students"
                )
                st.plotly_chart(fig, use_container_width=True)

        except Exception as exc:
            st.error(f"Could not read this CSV file: {exc}")
    else:
        st.info("Upload a CSV file to view dataset statistics.")

    st.divider()
    try:
        load_models()
        st.success("Both trained ML models are loaded and ready.")
    except Exception as exc:
        st.error(f"Could not load ML models: {exc}")


# ---------------------------------------------------------
# SINGLE STUDENT PREDICTION
# ---------------------------------------------------------
elif page == "Predict Performance":
    st.title("🔮 Predict Individual Student Performance")
    st.write(
        "Enter the student's current academic information. "
        "The model estimates overall marks and failure risk."
    )

    with st.form("single_student_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=15, max_value=80, value=23)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            department = st.selectbox(
                "Department",
                [
                    "Software Engineering",
                    "Computer Science",
                    "Information Technology",
                    "Electrical Engineering",
                    "Business Administration",
                ],
            )

        with col2:
            learning_mode = st.selectbox(
                "Learning Mode",
                ["On-campus", "Online", "Hybrid"]
            )
            study_hours = st.number_input(
                "Study Hours per Day",
                min_value=0.0,
                max_value=24.0,
                value=4.0,
                step=0.5
            )
            attendance = st.number_input(
                "Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                value=80.0
            )

        with col3:
            assignment = st.number_input(
                "Assignment Marks",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )
            quiz = st.number_input(
                "Quiz Average Marks",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )
            midterm = st.number_input(
                "Midterm Marks",
                min_value=0.0,
                max_value=100.0,
                value=65.0
            )

        submitted = st.form_submit_button(
            "Predict Student Performance",
            type="primary",
            use_container_width=True
        )

    if submitted:
        student_data = {
            "age": int(age),
            "gender": gender,
            "department": department,
            "learning_mode": learning_mode,
            "study_hours_per_day": float(study_hours),
            "attendance_percentage": float(attendance),
            "assignment_marks": float(assignment),
            "quiz_average_marks": float(quiz),
            "midterm_marks": float(midterm),
        }

        try:
            with st.spinner("Running the trained ML models..."):
                regression_model, classification_model = load_models()
                result = generate_prediction(
                    student_data, regression_model, classification_model
                )

            st.session_state.single_prediction = result
            st.session_state.single_student_data = student_data

        except Exception as exc:
            st.error(f"Could not process prediction: {exc}")

    result = st.session_state.single_prediction

    if result:
        st.divider()
        st.subheader("Prediction Results")

        predicted_marks = result.get("predicted_marks")
        predicted_result = result.get("predicted_result")
        fail_probability = result.get("fail_probability")
        risk_level = result.get("risk_level")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Predicted Overall Marks",
            f"{predicted_marks:.2f}" if isinstance(predicted_marks, (int, float)) else "N/A"
        )

        c2.metric(
            "Predicted Result",
            str(predicted_result) if predicted_result else "Not available"
        )

        c3.metric(
            "Failure Probability",
            f"{fail_probability:.2f}%" if isinstance(fail_probability, (int, float)) else "N/A"
        )

        c4.metric(
            "Risk Level",
            str(risk_level) if risk_level else "N/A"
        )

        recommendations = result.get("recommendations", [])
        if recommendations:
            st.subheader("Recommendations")
            if isinstance(recommendations, list):
                for recommendation in recommendations:
                    st.write(f"• {recommendation}")
            else:
                st.write(recommendations)

        with st.expander("View submitted student data and full prediction response"):
            st.json(st.session_state.single_student_data)
            st.json(result)


# ---------------------------------------------------------
# BULK STUDENT ANALYSIS
# ---------------------------------------------------------
elif page == "Student Analysis":
    st.title("📊 Bulk Student Analysis")
    st.write(
        "Upload a CSV containing the nine model input columns. "
        "The API will predict marks, Pass/Fail result, failure probability, "
        "and risk level for every student."
    )

    st.info(
        "The model requires: age, gender, department, learning_mode, "
        "study_hours_per_day, attendance_percentage, assignment_marks, "
        "quiz_average_marks, and midterm_marks."
    )

    uploaded_file = st.file_uploader(
        "Upload student data (CSV)",
        type=["csv"],
        key="analysis_csv"
    )

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")
            st.dataframe(input_df.head(10), use_container_width=True)

            valid, message = validate_student_data(input_df)

            if not valid:
                st.error(message)
            else:
                st.success(message)

                if len(input_df) == 0:
                    st.warning("The uploaded CSV contains no student records.")
                elif len(input_df) > 1000:
                    st.error(
                        "Please upload no more than 1,000 students at a time."
                    )
                else:
                    st.write(f"Ready to predict **{len(input_df)} students**.")

                    if st.button(
                        "Run Bulk Predictions",
                        type="primary",
                        use_container_width=True
                    ):
                        try:
                            records = prepare_api_records(input_df)

                            with st.spinner(
                                f"Predicting results for {len(records)} students..."
                            ):
                                regression_model, classification_model = load_models()
                                all_predictions = predict_batch(
                                    records, regression_model, classification_model
                                )

                            if len(all_predictions) != len(input_df):
                                raise ValueError(
                                    "The models returned a different number of "
                                    "predictions than the number of uploaded students."
                                )

                            predictions_df = pd.DataFrame(all_predictions)

                            # Preserve original student data and append predictions.
                            final_df = pd.concat(
                                [
                                    input_df.reset_index(drop=True),
                                    predictions_df.reset_index(drop=True)
                                ],
                                axis=1
                            )

                            st.session_state.analysis_df = final_df
                            st.success(
                                f"Successfully generated predictions for "
                                f"{len(final_df)} students."
                            )

                        except Exception as exc:
                            st.error(f"Bulk analysis failed: {exc}")

        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")

    # Show the latest completed analysis even after Streamlit reruns.
    analysis_df = st.session_state.analysis_df

    if analysis_df is not None:
        st.divider()
        st.subheader("Student Prediction Results")

        preferred_columns = [
            "student_id",
            "predicted_marks",
            "predicted_result",
            "fail_probability",
            "risk_level",
        ]
        display_columns = [
            col for col in preferred_columns if col in analysis_df.columns
        ]

        if not display_columns:
            display_columns = analysis_df.columns.tolist()

        st.dataframe(
            analysis_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        if "predicted_result" in analysis_df.columns:
            result_counts = (
                analysis_df["predicted_result"]
                .astype(str)
                .str.title()
                .value_counts()
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Students Analysed", len(analysis_df))
            m2.metric("Predicted Pass", int(result_counts.get("Pass", 0)))
            m3.metric("Predicted Fail", int(result_counts.get("Fail", 0)))

            chart_df = result_counts.rename_axis("Predicted Result").reset_index(name="Students")
            fig = px.pie(
                chart_df,
                names="Predicted Result",
                values="Students",
                hole=0.45
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error(
                "The batch prediction results do not include predicted_result."
            )

        st.download_button(
            "Download Complete Prediction Results (CSV)",
            data=make_download_csv(analysis_df),
            file_name="student_prediction_results.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("Clear Latest Analysis"):
            st.session_state.analysis_df = None
            st.rerun()


# ---------------------------------------------------------
# RISK ANALYSIS
# ---------------------------------------------------------
elif page == "Risk Analysis":
    st.title("⚠️ Student Risk Analysis")

    analysis_df = st.session_state.analysis_df

    if analysis_df is None:
        st.info(
            "First run a bulk prediction from the Student Analysis page. "
            "The risk analysis will then appear here."
        )
    elif "risk_level" not in analysis_df.columns:
        st.error("The analysis data does not contain a risk_level column.")
    else:
        risk_counts = (
            analysis_df["risk_level"]
            .astype(str)
            .value_counts()
            .reindex(["High Risk", "Medium Risk", "Low Risk"], fill_value=0)
            .rename_axis("Risk Level")
            .reset_index(name="Students")
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("High Risk", int(risk_counts.loc[0, "Students"]))
        c2.metric("Medium Risk", int(risk_counts.loc[1, "Students"]))
        c3.metric("Low Risk", int(risk_counts.loc[2, "Students"]))

        fig = px.bar(
            risk_counts,
            x="Risk Level",
            y="Students",
            text="Students",
            title="Student Risk Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

        high_risk_df = analysis_df[
            analysis_df["risk_level"].astype(str) == "High Risk"
        ]

        st.subheader("High-Risk Students")
        if high_risk_df.empty:
            st.success("No students are currently classified as High Risk.")
        else:
            cols = [
                col for col in [
                    "student_id",
                    "predicted_marks",
                    "predicted_result",
                    "fail_probability",
                    "risk_level",
                ]
                if col in high_risk_df.columns
            ]
            st.dataframe(
                high_risk_df[cols] if cols else high_risk_df,
                use_container_width=True,
                hide_index=True
            )


# ---------------------------------------------------------
# RECOMMENDATIONS
# ---------------------------------------------------------
elif page == "Recommendations":
    st.title("💡 Student Recommendations")

    result = st.session_state.single_prediction

    if result is None:
        st.info(
            "Run a prediction from the Predict Performance page to view "
            "the recommendations generated from the student's academic inputs."
        )
    else:
        recommendations = result.get("recommendations", [])

        if recommendations:
            st.subheader("Recommendations for the Latest Student")
            if isinstance(recommendations, list):
                for index, recommendation in enumerate(recommendations, start=1):
                    st.write(f"{index}. {recommendation}")
            else:
                st.write(recommendations)
        else:
            st.info(
                "No recommendations are available for the latest prediction."
            )

    analysis_df = st.session_state.analysis_df
    if analysis_df is not None and "risk_level" in analysis_df.columns:
        st.divider()
        st.subheader("Students Who May Need Attention")

        attention_df = analysis_df[
            analysis_df["risk_level"].astype(str).isin(
                ["High Risk", "Medium Risk"]
            )
        ]

        if attention_df.empty:
            st.success("No Medium- or High-Risk students in the latest analysis.")
        else:
            cols = [
                col for col in [
                    "student_id",
                    "predicted_marks",
                    "predicted_result",
                    "fail_probability",
                    "risk_level",
                ]
                if col in attention_df.columns
            ]
            st.dataframe(
                attention_df[cols] if cols else attention_df,
                use_container_width=True,
                hide_index=True
            )


# ---------------------------------------------------------
# ABOUT MODEL
# ---------------------------------------------------------
elif page == "About Model":
    st.title("ℹ️ About This ML System")

    st.markdown(
        """
        This project combines two machine-learning models:

        **1. Linear Regression**
        - Estimates a student's overall course marks.

        **2. Logistic Regression**
        - Predicts the student's class: Pass or Fail.
        - Provides a failure probability used for risk analysis.

        **Risk levels**
        - Low Risk: failure probability below 30%.
        - Medium Risk: failure probability from 30% to below 70%.
        - High Risk: failure probability of 70% or above.

        **Model input features**
        - Age
        - Gender
        - Department
        - Learning mode
        - Study hours per day
        - Attendance percentage
        - Assignment marks
        - Quiz average marks
        - Midterm marks

        **Important limitations**
        - Predictions are estimates, not guaranteed academic outcomes.
        - The model's reliability depends on the quality and representativeness
          of its training data.
        - Recommendations are generated using rule-based logic; they are not a separately trained recommendation model.
        - The uploaded CSV must use the same feature definitions and units
          used during model training.
        """
    )

    st.divider()
    st.caption(
        "Student Academic Performance Prediction & Recommendation System"
    )
