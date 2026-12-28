import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Survival Prediction")
st.write("Machine Learning Based Passenger Survival Prediction")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/train.csv")

df = load_data()

# Data preprocessing
data = df.copy()

data["Age"] = data["Age"].fillna(data["Age"].median())
data["Fare"] = data["Fare"].fillna(data["Fare"].median())
data["Embarked"] = data["Embarked"].fillna(
    data["Embarked"].mode()[0]
)

data["Sex"] = data["Sex"].map({
    "male": 0,
    "female": 1
})

data["Embarked"] = data["Embarked"].map({
    "S": 0,
    "C": 1,
    "Q": 2
})

features = [
    "Pclass", "Sex", "Age",
    "SibSp", "Parch", "Fare", "Embarked"
]

X = data[features].values.astype(float)
y = data["Survived"].values

# Train-test split
np.random.seed(42)

indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx = indices[split:]

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

# Feature scaling
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# KNN Machine Learning Algorithm
def knn_predict(train_X, train_y, test_X, k=5):

    predictions = []

    for point in test_X:

        distances = np.sqrt(
            np.sum((train_X - point) ** 2, axis=1)
        )

        nearest = np.argsort(distances)[:k]

        votes = train_y[nearest]

        prediction = np.bincount(
            votes.astype(int)
        ).argmax()

        predictions.append(prediction)

    return np.array(predictions)


# Model testing
test_predictions = knn_predict(
    X_train, y_train, X_test
)

accuracy = np.mean(test_predictions == y_test)

# Sidebar
st.sidebar.header("Passenger Details")

pclass = st.sidebar.selectbox(
    "Passenger Class", [1, 2, 3]
)

sex = st.sidebar.selectbox(
    "Gender", ["Male", "Female"]
)

age = st.sidebar.slider("Age", 1, 80, 25)

sibsp = st.sidebar.number_input(
    "Siblings/Spouses", 0, 10, 0
)

parch = st.sidebar.number_input(
    "Parents/Children", 0, 10, 0
)

fare = st.sidebar.number_input(
    "Ticket Fare", min_value=0.0, value=30.0
)

embarked = st.sidebar.selectbox(
    "Port of Embarkation",
    ["Southampton", "Cherbourg", "Queenstown"]
)

# Prediction
if st.button("Predict Survival"):

    sex_value = 1 if sex == "Female" else 0

    embarked_value = {
        "Southampton": 0,
        "Cherbourg": 1,
        "Queenstown": 2
    }[embarked]

    passenger = np.array([[
        pclass, sex_value, age,
        sibsp, parch, fare, embarked_value
    ]], dtype=float)

    passenger = (passenger - mean) / std

    prediction = knn_predict(
        X_train, y_train, passenger
    )

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("🎉 Passenger is predicted to SURVIVE!")
    else:
        st.error("Passenger is predicted NOT TO SURVIVE.")

# Model performance
st.divider()

st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Model Accuracy",
    f"{accuracy * 100:.2f}%"
)

col2.metric(
    "Training Records",
    len(X_train)
)

with st.expander("View Dataset"):
    st.dataframe(df.head(20))

st.caption("Titanic Survival Prediction | InternCircle Project")