from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Abalone Age", page_icon="🐚", layout="wide")
st.title("Abalone age predictor 🐚")
st.write("Explore the data, then predict an abalone's **rings** and age.")

HERE = Path(__file__).parent
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
NUMERIC = ["Length", "Diameter", "Height", "Whole_weight",
           "Shucked_weight", "Viscera_weight", "Shell_weight"]
MODELS = {"Random Forest": "random_forest_regression",
          "KNN": "knn_regression"}


# ---- 1. Data ----
@st.cache_data
def load_data():
    local = HERE / "data" / "abalone.data"
    return pd.read_csv(local if local.exists() else URL,
                       header=None, names=["Sex", *NUMERIC, "Rings"])


df = load_data()
st.dataframe(df, hide_index=True, height=250)

col1, col2, col3 = st.columns(3)
col1.metric("Abalone", len(df))
col2.metric("Average rings", f"{df['Rings'].mean():.1f}")
col3.metric("Missing values", int(df.isna().sum().sum()))

tab_sex, tab_rings, tab_predict = st.tabs(
    ["Rings by sex", "Ring counts", "Predict"])

# ---- 2. Charts ----
with tab_sex:
    rate = df.groupby("Sex")["Rings"].mean()
    st.bar_chart(rate, y_label="Average rings")
    st.info(f"Infants average {rate['I']:.1f} rings, compared with "
            f"{rate['F']:.1f} for females and {rate['M']:.1f} for males.")

with tab_rings:
    st.bar_chart(df["Rings"].value_counts().sort_index(),
                 x_label="Rings", y_label="Abalone")
    st.info("Most abalone have 8 to 11 rings. Very young and very old "
            "ones are rare, so they are harder to predict.")


# ---- 3. Predict ----
@st.cache_resource
def load_model(name):
    base = HERE / "models" / name
    return tuple(joblib.load(f"{base}{end}.joblib")
                 for end in ("", "_encoder", "_scaler"))


with tab_predict:
    choice = st.selectbox("Model", list(MODELS))
    with st.form("predict_form"):
        left, right = st.columns(2)
        sex = left.selectbox(
            "Sex", ["F", "M", "I"], index=None,
            format_func={"F": "Female", "M": "Male", "I": "Infant"}.get)
        boxes = [right, left, right, left, right, left, right]
        values = {}
        for name, box in zip(NUMERIC, boxes):
            unit = "g" if "weight" in name else "mm"
            values[name] = box.number_input(
                f"{name.replace('_', ' ')} ({unit})",
                min_value=0.0, value=None)
        submitted = st.form_submit_button("Predict")

    if submitted:
        if sex is None or None in values.values():
            st.error("Please fill in every field.")
        else:
            model, encoder, scaler = load_model(MODELS[choice])
            # The data file stores mm and grams divided by 200
            numbers = pd.DataFrame([values]) / 200
            X = np.hstack([encoder.transform(pd.DataFrame({"Sex": [sex]})),
                           scaler.transform(numbers)])
            rings = model.predict(X)[0]
            a, b = st.columns(2)
            a.metric("Predicted rings", f"{rings:.1f}")
            b.metric("Estimated age (years)", f"{rings + 1.5:.1f}")
