"""Transaction explorer and integrated transaction analysis workspace."""

from datetime import datetime

import streamlit as st

from src.database import get_engine, save_prediction_and_alert
from src.predict import load_artifacts, predict_single_transaction
from src.risk_scoring import RiskThresholds
from src.ui_helpers import load_app_data, render_app_theme

render_app_theme()
st.title("Transactions")
st.caption("Search transaction activity and run fraud risk analysis from one workspace.")

df, _ = load_app_data()
if df.empty:
    st.warning("No transactions found.")
    st.stop()

explore_tab, analyze_tab = st.tabs(["Transaction explorer", "Analyze transaction"])

with explore_tab:
    with st.expander("Filters", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        search = c1.text_input("Account ID or customer")
        pm_filter = c2.multiselect("Payment method", sorted(df["payment_method"].dropna().unique().tolist()))
        loc_filter = c3.multiselect("Location", sorted(df["location"].dropna().unique().tolist()))
        fraud_filter = c4.selectbox("Dataset label", ["All", "Fraudulent", "Legitimate"])

        min_amount = float(df["transaction_amount"].min())
        max_amount = float(df["transaction_amount"].max())
        if min_amount < max_amount:
            amount_range = st.slider(
                "Transaction amount range (₹)", min_amount, max_amount,
                (min_amount, max_amount),
            )
        else:
            amount_range = (min_amount, max_amount)

    filtered = df.copy()
    if search:
        mask = (
            filtered["account_id"].astype(str).str.contains(search, case=False, na=False)
            | filtered["customer_name"].astype(str).str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]
    if pm_filter:
        filtered = filtered[filtered["payment_method"].isin(pm_filter)]
    if loc_filter:
        filtered = filtered[filtered["location"].isin(loc_filter)]
    if fraud_filter == "Fraudulent":
        filtered = filtered[filtered["is_fraud"] == 1]
    elif fraud_filter == "Legitimate":
        filtered = filtered[filtered["is_fraud"] == 0]
    filtered = filtered[
        filtered["transaction_amount"].between(amount_range[0], amount_range[1])
    ]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} transactions")
    st.dataframe(
        filtered.head(500), use_container_width=True, hide_index=True,
        column_config={
            "transaction_amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
            "transaction_time": st.column_config.DatetimeColumn("Transaction time", format="D MMM YYYY, HH:mm"),
            "is_fraud": st.column_config.NumberColumn("Dataset fraud label", format="%d"),
        },
    )
    if not filtered.empty:
        with st.expander("Inspect a transaction"):
            selected = st.selectbox("Transaction ID", filtered["transaction_id"].head(200).tolist())
            selected_row = filtered[filtered["transaction_id"] == selected].iloc[0]
            st.json(selected_row.to_dict(), expanded=False)

with analyze_tab:
    st.markdown("#### Score transaction risk")
    st.caption("Run the trained classifier and anomaly detector. High-risk existing transactions can be saved to the MySQL alert queue.")
    mode = st.radio("Transaction input", ["Select an existing transaction", "Enter a custom transaction"], horizontal=True)
    transaction_input = {}
    selected_transaction_id = None

    if mode == "Select an existing transaction":
        recent = df.sort_values("transaction_time", ascending=False).head(500)
        selected_transaction_id = st.selectbox("Transaction to analyze", recent["transaction_id"].tolist())
        row = recent[recent["transaction_id"] == selected_transaction_id].iloc[0]
        transaction_input = row.to_dict()
        summary = st.columns(4)
        summary[0].metric("Amount", f"₹{float(row['transaction_amount']):,.2f}")
        summary[1].metric("Category", str(row["merchant_category"]))
        summary[2].metric("Location", str(row["location"]))
        summary[3].metric("Payment method", str(row["payment_method"]))
    else:
        c1, c2, c3 = st.columns(3)
        amount = c1.number_input("Transaction amount (₹)", min_value=1.0, max_value=1_000_000.0, value=25_000.0)
        category = c2.selectbox("Merchant category", ["Retail", "Travel", "Food", "Electronics", "Wire Transfer", "Crypto"])
        payment_method = c3.selectbox("Payment method", ["Credit Card", "Debit Card", "UPI", "Net Banking", "Wire Transfer"])
        c4, c5, c6 = st.columns(3)
        location = c4.selectbox("Location", ["Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Chennai", "London", "Singapore", "Unknown"])
        account_type = c5.selectbox("Account type", ["Savings", "Checking", "Credit", "Business"])
        hour = c6.slider("Hour of day", 0, 23, 2)
        transaction_input = {
            "transaction_amount": amount,
            "transaction_time": datetime(2025, 6, 15, hour, 30),
            "account_created_at": datetime(2024, 1, 1),
            "merchant_category": category,
            "location": location,
            "payment_method": payment_method,
            "account_type": account_type,
        }

    with st.expander("Risk band thresholds"):
        if "risk_low_max" not in st.session_state:
            st.session_state["risk_low_max"] = 30
        if "risk_high_min" not in st.session_state:
            st.session_state["risk_high_min"] = 70
        low_max = st.slider("Low risk maximum score", 10, 50, key="risk_low_max")
        high_min = st.slider("High risk minimum score", 55, 95, key="risk_high_min")

    if st.button("Run fraud analysis", type="primary", use_container_width=True):
        try:
            pipeline, isolation_forest, model_metrics = load_artifacts()
            result = predict_single_transaction(
                transaction_input, pipeline, isolation_forest,
                RiskThresholds(low_max=float(low_max), high_min=float(high_min)),
            )
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()

        result_cols = st.columns(4)
        result_cols[0].metric("Fraud probability", f"{result['fraud_probability']:.1%}")
        result_cols[1].metric("Risk score", f"{result['risk_score']:.0f}/100")
        result_cols[2].metric("Risk band", result["risk_level"])
        result_cols[3].metric("Anomaly signal", "Unusual" if result["is_anomaly"] else "Normal")
        if result["risk_level"] == "High":
            st.error(result["recommendation"])
        elif result["risk_level"] == "Medium":
            st.warning(result["recommendation"])
        else:
            st.success(result["recommendation"])
        st.markdown("**Model-supported signals**")
        for reason in result["reasons"]:
            st.markdown(f"- {reason}")
        st.caption("An anomaly is an unusual statistical pattern, not proof of fraud.")

        if selected_transaction_id is not None:
            engine = get_engine()
            if engine is None:
                st.warning("MySQL is unavailable; this result was not persisted.")
            else:
                try:
                    auto_create_alert = st.session_state.get("auto_create_high_risk_alerts", True)
                    _, alert_id = save_prediction_and_alert(
                        engine, int(selected_transaction_id), result["fraud_probability"],
                        result["risk_score"], result["risk_level"],
                        model_metrics.get("model_name", "RandomForestClassifier"),
                        create_alert=(result["risk_level"] == "High" and auto_create_alert),
                    )
                    if alert_id is not None:
                        st.success("High-risk alert added to the Alerts queue.")
                    elif result["risk_level"] == "High":
                        st.info("Automatic alert creation is disabled in Settings.")
                except Exception as exc:
                    st.warning(f"Could not persist the prediction: {exc}")
        else:
            st.info("Custom transaction scored. It is not saved because it has no database transaction ID.")
