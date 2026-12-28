```python
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict the chance of survival.")

# Load saved machine learning model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Please ensure model.joblib is in the project folder.")
    st.stop()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Passenger inputs
st.header("Passenger Details")

pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.radio("Gender", ["female", "male"])

age = st.slider("Age", 1, 80, 30)

sibsp = st.slider("Number of Siblings/Spouses", 0, 8, 0)

parch = st.slider("Number of Parents/Children", 0, 6, 0)

fare = st.slider("Ticket Fare", 0.0, 500.0, 30.0)

embarked = st.selectbox(
    "Port of Embarkation",
    ["S", "C", "Q"]
)

# Prediction button
if st.button("Predict Survival"):

    try:
        features = [
            "Pclass", "Sex", "Age", "SibSp",
            "Parch", "Fare", "Embarked"
        ]

        passenger = pd.DataFrame(
            [[pclass, sex, age, sibsp, parch, fare, embarked]],
            columns=features
        )

        prediction = model.predict(passenger)[0]
        probability = model.predict_proba(passenger)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Chance of Survival",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("🎉 The model predicts that this passenger would survive!")
        else:
            st.error("The model predicts that this passenger would not survive.")

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.caption(
    "This educational application uses a K-Nearest Neighbors model "
    "trained on the Titanic passenger training dataset."
)
st.caption("Predictions are estimates, not guarantees.")
```