"""FraudGuard system and alert settings."""

import os

import streamlit as st

from src.database import get_engine
from src.predict import load_artifacts
from src.ui_helpers import render_app_theme

render_app_theme()
st.title("Settings")
st.caption("Configure risk bands and high-risk alert handling for this session.")

engine = get_engine()
try:
    _, _, model_metrics = load_artifacts()
    model_ready = True
    model_name = model_metrics.get("model_name", "Random Forest")
except FileNotFoundError:
    model_ready = False
    model_name = "Model artifacts not found"

db_col, model_col = st.columns(2)
with db_col:
    with st.container(border=True):
        st.markdown("#### Database connection")
        st.metric("MySQL", "Connected" if engine else "Unavailable")
        st.caption(f"{os.getenv('DB_HOST', 'localhost')}:{os.getenv('DB_PORT', '3306')} · {os.getenv('DB_NAME', 'fraud_detection')}")
        if not engine:
            st.warning("Start MySQL and check the credentials in `.env`.")

with model_col:
    with st.container(border=True):
        st.markdown("#### Fraud model")
        st.metric("Model status", "Ready" if model_ready else "Needs training")
        st.caption(model_name)
        if model_ready:
            st.caption(f"Held-out PR-AUC {float(model_metrics.get('pr_auc', 0)):.3f} · F1 {float(model_metrics.get('f1_score', 0)):.3f}")
        else:
            st.code("python -m src.train_model", language="bash")

st.markdown("### Risk scoring")
st.caption("Set the score bands used by the transaction analyzer. Scores range from 0 to 100.")
if "risk_low_max" not in st.session_state:
    st.session_state["risk_low_max"] = 30
if "risk_high_min" not in st.session_state:
    st.session_state["risk_high_min"] = 70

low_col, high_col = st.columns(2)
low_col.slider("Low risk maximum", min_value=10, max_value=50, key="risk_low_max")
high_col.slider("High risk minimum", min_value=55, max_value=95, key="risk_high_min")
st.caption(
    f"Low: 0–{st.session_state['risk_low_max']}  ·  "
    f"Medium: between thresholds  ·  "
    f"High: {st.session_state['risk_high_min']}–100"
)

st.markdown("### Alert handling")
if "auto_create_high_risk_alerts" not in st.session_state:
    st.session_state["auto_create_high_risk_alerts"] = True
st.toggle(
    "Create an alert automatically for High-risk transactions",
    key="auto_create_high_risk_alerts",
    help="When enabled, analyzing an existing transaction with a High risk band adds an Open alert to the Alerts queue.",
)
st.caption("Settings apply to this Streamlit session. Database connection values are managed in the local `.env` file.")
