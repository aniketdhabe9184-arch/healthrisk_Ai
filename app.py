import os
import pickle
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="HealthRisk AI | Diabetes & Hypertension",
    page_icon="🩺",
    layout="wide"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    names = [
        "diabetes_model.pkl", "hypertension_model.pkl",
        "diabetes_scaler.pkl", "diabetes_pca.pkl"
    ]
    loaded = {}
    for name in names:
        with open(os.path.join(APP_DIR, name), "rb") as file:
            loaded[name] = pickle.load(file)
    return loaded

try:
    artifacts = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model files: {exc}")
    st.stop()

diabetes_model = artifacts["diabetes_model.pkl"]
hypertension_model = artifacts["hypertension_model.pkl"]
diabetes_scaler = artifacts["diabetes_scaler.pkl"]
diabetes_pca = artifacts["diabetes_pca.pkl"]

GENDER_CODES = {"Female": 0, "Male": 1, "Other": 2}
SMOKING_CODES = {
    "No Info": 0, "Current": 1, "Ever": 2,
    "Former": 3, "Never": 4, "Not current": 5
}

st.title("🩺 HealthRisk AI")
st.caption("Machine-learning demonstration for Diabetes and Hypertension")
st.info(
    "Educational demonstration only — this model is not a medical diagnosis "
    "or a substitute for a qualified healthcare professional."
)

with st.sidebar:
    st.header("About this project")
    st.write("Two XGBoost classifiers are used:")
    st.write("• Diabetes: your supplied trained model")
    st.write("• Hypertension: corrected model trained from your supplied CSV")
    st.divider()
    st.caption("Enter accurate measurements and use consistent units.")

tab_diabetes, tab_hypertension, tab_about = st.tabs(
    ["🩸 Diabetes Prediction", "❤️ Hypertension Prediction", "ℹ️ About"]
)

def common_inputs(key):
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", list(GENDER_CODES), key=f"{key}_gender")
        age = st.number_input("Age (years)", min_value=0.0, max_value=120.0,
                              value=35.0, step=1.0, key=f"{key}_age")
        bmi = st.number_input("BMI (kg/m²)", min_value=5.0, max_value=100.0,
                              value=25.0, step=0.1, key=f"{key}_bmi")
        smoking = st.selectbox("Smoking history", list(SMOKING_CODES),
                                key=f"{key}_smoking")
    with c2:
        heart_disease = st.selectbox("History of heart disease", ["No", "Yes"],
                                     key=f"{key}_heart")
        hba1c = st.number_input("HbA1c level (%)", min_value=2.0, max_value=20.0,
                                value=5.5, step=0.1, key=f"{key}_hba1c")
        glucose = st.number_input("Blood glucose (mg/dL)", min_value=20,
                                  max_value=600, value=100, step=1,
                                  key=f"{key}_glucose")
    return {
        "gender": GENDER_CODES[gender],
        "age": float(age),
        "heart_disease": 1 if heart_disease == "Yes" else 0,
        "smoking_history": SMOKING_CODES[smoking],
        "bmi": float(bmi),
        "HbA1c_level": float(hba1c),
        "blood_glucose_level": int(glucose)
    }

def show_result(model, row, condition):
    prediction = int(model.predict(row)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(row)[0][1])
    if prediction == 1:
        st.error(f"Model output: Positive class for {condition}")
    else:
        st.success(f"Model output: Negative class for {condition}")
    if probability is not None:
        st.metric("Model probability for positive class", f"{probability * 100:.1f}%")
        st.progress(max(0.0, min(1.0, probability)))
    st.warning(
        "This is a model output, not a diagnosis or an individual's clinically "
        "validated probability of disease. Discuss concerns or test results "
        "with a healthcare professional."
    )

with tab_diabetes:
    st.subheader("Diabetes prediction")
    st.write("Provide the eight inputs used by the diabetes model.")
    values = common_inputs("diabetes")
    c1, c2 = st.columns(2)
    with c1:
        hypertension = st.selectbox("Known hypertension", ["No", "Yes"],
                                    key="diabetes_hypertension")
    row = pd.DataFrame([{
        "gender": values["gender"],
        "age": values["age"],
        "hypertension": 1 if hypertension == "Yes" else 0,
        "heart_disease": values["heart_disease"],
        "smoking_history": values["smoking_history"],
        "bmi": values["bmi"],
        "HbA1c_level": values["HbA1c_level"],
        "blood_glucose_level": values["blood_glucose_level"]
    }], columns=[
        "gender", "age", "hypertension", "heart_disease", "smoking_history",
        "bmi", "HbA1c_level", "blood_glucose_level"
    ])
    if st.button("Predict Diabetes", type="primary", use_container_width=True):
        try:
            scaled = diabetes_scaler.transform(row)
            transformed = diabetes_pca.transform(scaled)
            show_result(diabetes_model, transformed, "diabetes")
        except Exception as exc:
            st.exception(exc)

with tab_hypertension:
    st.subheader("Hypertension prediction")
    st.write("Provide the eight inputs used by the corrected hypertension model.")
    values = common_inputs("hypertension")
    diabetes_status = st.selectbox(
        "Known diabetes status", ["No", "Yes"], key="hypertension_diabetes"
    )
    row = pd.DataFrame([{
        "gender": values["gender"],
        "age": values["age"],
        "diabetes": 1 if diabetes_status == "Yes" else 0,
        "heart_disease": values["heart_disease"],
        "smoking_history": values["smoking_history"],
        "bmi": values["bmi"],
        "HbA1c_level": values["HbA1c_level"],
        "blood_glucose_level": values["blood_glucose_level"]
    }], columns=[
        "gender", "age", "diabetes", "heart_disease", "smoking_history",
        "bmi", "HbA1c_level", "blood_glucose_level"
    ])
    if st.button("Predict Hypertension", type="primary", use_container_width=True):
        try:
            show_result(hypertension_model, row, "hypertension")
        except Exception as exc:
            st.exception(exc)

with tab_about:
    st.subheader("Model and data notes")
    st.markdown("""
    - Both models are XGBoost classifiers.
    - The Diabetes tab uses the supplied `Diabetes_model.pkl`. Its input is
      standardized and transformed with an 8-component PCA, reconstructed
      from the supplied CSV to match the notebook workflow.
    - The supplied `hypertension_model.pkl` was byte-for-byte identical to
      `Diabetes_model.pkl`. In the notebook, the hypertension section also
      saves the wrong model variable and does not set hypertension as the
      target. Therefore, this project includes a **corrected hypertension
      model** trained with `hypertension` as the target and excludes that
      target from its input features.
    - The original dataset uses label-encoded categories. The app uses the
      same alphabetical encoding: Female=0, Male=1, Other=2; and smoking
      history No Info=0, current=1, ever=2, former=3, never=4, not current=5.
    """)
    st.caption("Training/test split accuracy for the corrected hypertension model: "
               f"{100 * 0.92038482:.2f}% (see README for context).")
