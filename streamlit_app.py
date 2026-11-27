"""Streamlit frontend for the Iris Classifier API.

The UI deliberately holds no model and does not import scikit-learn. It
collects four measurements, posts them to the FastAPI service and renders
whatever comes back. Keeping inference behind the API is what makes this one
pipeline instead of two programs that happen to share a dataset.
"""

import os

import pandas as pd
import requests
import streamlit as st

# Inside docker compose the API is reachable by service name, on the host it
# is localhost; the address therefore comes from the environment.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TIMEOUT = 10

st.set_page_config(page_title="Iris Classifier", page_icon="*", layout="centered")


def get_health() -> dict | None:
    """Ask the API which model it currently serves."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


st.title("Iris Classifier")
st.caption("Streamlit frontend over a FastAPI service backed by the MLflow Model Registry")

# --- sidebar: where the prediction actually comes from --------------------
health = get_health()
with st.sidebar:
    st.subheader("Service")
    st.code(API_URL, language=None)
    if health is None:
        st.error("API unreachable")
        st.caption("Start the API, then reload this page.")
    else:
        st.success("API is up")
        st.metric("Model version", health.get("model_version") or "local file")
        st.caption(f"Source: `{health.get('model_source')}`")
        if health.get("run_id"):
            st.caption(f"Run: `{health['run_id'][:12]}...`")

# --- input form -----------------------------------------------------------
st.subheader("Measurements")
left, right = st.columns(2)
with left:
    sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
    petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.3, 0.1)
with right:
    sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
    petal_width = st.slider("Petal width (cm)", 0.1, 2.6, 1.3, 0.1)

if st.button("Predict", type="primary", use_container_width=True):
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as exc:
        st.error(f"Request failed: {exc}")
    else:
        result = response.json()
        st.success(f"Prediction: **{result['prediction']}**")

        c1, c2 = st.columns(2)
        c1.metric("Confidence", f"{result['confidence']:.1%}")
        c2.metric("Served by", f"v{result['model_version']}"
                  if result.get("model_version") else "local file")

        st.subheader("Class probabilities")
        # A dict of three scalars would be read as one row with three columns,
        # i.e. a single stacked bar. Indexing by class name gives one bar each.
        probs = result["probabilities"]
        st.bar_chart(
            pd.DataFrame({"probability": list(probs.values())}, index=list(probs))
        )

        with st.expander("Raw response"):
            st.json(result)
