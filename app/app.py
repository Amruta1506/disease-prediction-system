import streamlit as st
import pickle
import numpy as np
import os

# =====================================================
# PAGE SETTINGS
# =====================================================

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🩺",
    layout="centered"
)

# =====================================================
# LOAD MODEL
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "..", "models", "trained_model.pkl")

if not os.path.exists(model_path):
    st.error("❌ Model file not found!")
    st.stop()

try:
    with open(model_path, "rb") as file:
        model = pickle.load(file)

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# =====================================================
# TITLE
# =====================================================

st.title("🩺 Disease Prediction System")

st.write("Enter patient details to predict possible disease and doctor consultation.")

st.divider()

# =====================================================
# INPUT FIELDS
# =====================================================

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=0,
        max_value=120,
        value=25
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    fever = st.selectbox(
        "Fever",
        [0, 1],
        help="0 = No, 1 = Yes"
    )

    cough = st.selectbox(
        "Cough",
        [0, 1],
        help="0 = No, 1 = Yes"
    )

with col2:

    headache = st.selectbox(
        "Headache",
        [0, 1],
        help="0 = No, 1 = Yes"
    )

    chestpain = st.selectbox(
        "Chest Pain",
        [0, 1],
        help="0 = No, 1 = Yes"
    )

    bp = st.number_input(
        "Blood Pressure",
        min_value=50,
        max_value=250,
        value=120
    )

    sugar = st.number_input(
        "Sugar Level",
        min_value=50,
        max_value=500,
        value=100
    )

st.divider()

# =====================================================
# PREDICTION
# =====================================================

if st.button("Predict Disease"):

    # Convert Gender
    gender_numeric = 1 if gender == "Male" else 0

    # Feature Array
    features = np.array([[
        age,
        gender_numeric,
        fever,
        cough,
        headache,
        chestpain,
        bp,
        sugar
    ]])

    try:

        # Prediction
        prediction = model.predict(features)

        predicted_disease = prediction[0]

        # Confidence
        confidence = 0

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(features)
            confidence = round(np.max(probability) * 100, 2)

        st.subheader("🧾 Prediction Result")

        # =====================================================
        # DISEASE OUTPUT
        # =====================================================

        st.success(f"Predicted Disease: {predicted_disease}")

        st.info(f"Prediction Confidence: {confidence}%")

        # =====================================================
        # DOCTOR CONSULTATION
        # =====================================================

        st.subheader("👨‍⚕️ Recommended Doctor")

        disease = str(predicted_disease).lower()

        if disease == "flu":

            st.warning("Consult: General Physician")

            st.write("### 💡 Suggestions")
            st.write("• Drink warm fluids")
            st.write("• Take proper rest")
            st.write("• Monitor fever")

        elif disease == "diabetes":

            st.warning("Consult: Endocrinologist / Diabetes Specialist")

            st.write("### 💡 Suggestions")
            st.write("• Avoid sugar-rich foods")
            st.write("• Exercise daily")
            st.write("• Monitor glucose levels")

        elif disease == "heart disease":

            st.warning("Consult: Cardiologist")

            st.write("### 💡 Suggestions")
            st.write("• Avoid oily foods")
            st.write("• Reduce stress")
            st.write("• Monitor blood pressure")

        elif disease == "migraine":

            st.warning("Consult: Neurologist")

            st.write("### 💡 Suggestions")
            st.write("• Avoid stress")
            st.write("• Sleep properly")
            st.write("• Reduce screen exposure")

        else:

            st.warning("Consult: General Physician")

            st.write("### 💡 Suggestions")
            st.write("• Please consult a doctor for detailed diagnosis")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
        