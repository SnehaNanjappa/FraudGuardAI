"""FraudGuard AI multipage navigation controller."""

import streamlit as st

st.set_page_config(
    page_title="FraudGuard AI | Fraud Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/0_Dashboard.py", title="Dashboard", icon="🏠", default=True),
    st.Page("pages/1_Transactions.py", title="Transactions", icon="💳"),
    st.Page("pages/3_Risk_Analysis.py", title="Risk Analysis", icon="📊"),
    st.Page("pages/4_Fraud_Alerts.py", title="Alerts", icon="🔔"),
    st.Page("pages/5_Settings.py", title="Settings", icon="⚙️"),
]

st.sidebar.markdown(
    "<div style='padding:8px 4px 18px;font-size:1.1rem;font-weight:850;color:#f4f7ff'>"
    "🛡️ FraudGuard <span style='color:#48a8ff'>AI</span></div>",
    unsafe_allow_html=True,
)
navigation = st.navigation(pages, position="sidebar", expanded=True)
navigation.run()
