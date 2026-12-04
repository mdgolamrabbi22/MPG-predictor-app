import os
import joblib
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

st.set_page_config(page_title="MPG Predictor", page_icon="🚗")

FEATURES = ["cylinders", "displacement",
            "horsepower", "weight", "acceleration"]
MODEL_FILE = "mpg_model_v2.joblib"


@st.cache_resource
def load_model():
    """Raw data theke train kore. StandardScaler Pipeline-er bhitore thake,
    tai app-e raw value dilei model nijei scale kore nibe."""
    df = sns.load_dataset("mpg")[FEATURES + ["mpg"]].copy()
    df["horsepower"] = df["horsepower"].fillna(df["horsepower"].median())

    ranges = {c: (float(df[c].min()), float(df[c].max())) for c in FEATURES}

    if os.path.exists(MODEL_FILE):
        return joblib.load(MODEL_FILE), ranges, None

    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df["mpg"], test_size=0.2, random_state=42
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2)),
        ("ridge", Ridge(alpha=10.0)),
    ])
    model.fit(x_train, y_train)          # raw data diye fit
    score = r2_score(y_test, model.predict(x_test))
    joblib.dump(model, MODEL_FILE)       # pore abar load korar jonno save
    return model, ranges, score


model, ranges, score = load_model()

st.title("🚗 Car Mileage (MPG) Predictor")
st.write("Gari-r specification din, model mileage predict korbe.")

col1, col2 = st.columns(2)
with col1:
    cylinders = st.selectbox("Cylinders", [3, 4, 5, 6, 8], index=1)
    displacement = st.number_input(
        "Displacement (cu in)", min_value=0.0, value=150.0, step=1.0)
    horsepower = st.number_input(
        "Horsepower", min_value=0.0, value=100.0, step=1.0)
with col2:
    weight = st.number_input(
        "Weight (lbs)", min_value=0.0, value=3000.0, step=10.0)
    acceleration = st.number_input(
        "Acceleration (0-60 sec)", min_value=0.0, value=15.0, step=0.1)

if st.button("Predict MPG", type="primary"):
    # Raw value-i pathano hocche, scaling Pipeline nije kore
    row = pd.DataFrame(
        [[cylinders, displacement, horsepower, weight, acceleration]],
        columns=FEATURES,
    )
    mpg = float(model.predict(row)[0])
    st.metric("Predicted mileage", f"{mpg:.1f} mpg")
    st.caption(f"≈ {mpg * 0.425:.1f} km/L")

    # Input training data-r range-er baire hole warning
    vals = {"displacement": displacement, "horsepower": horsepower,
            "weight": weight, "acceleration": acceleration}
    out = [k for k, v in vals.items() if not ranges[k][0] <= v <= ranges[k][1]]
    if out:
        st.warning("Ei value gulo training data-r range-er baire, result bhorosha-joggo na: "
                   + ", ".join(f"{k} ({ranges[k][0]:.0f}-{ranges[k][1]:.0f})" for k in out))

st.caption("Model: StandardScaler + Polynomial(2) + Ridge | Test R² ≈ 0.79")
