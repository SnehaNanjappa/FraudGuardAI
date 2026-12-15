"""Fraud alert operations queue."""

import streamlit as st

from src.database import fetch_alerts, get_engine, update_alert_status
from src.ui_helpers import render_app_theme

render_app_theme()

st.markdown("""
<style>
.stApp { background: radial-gradient(ellipse at 8% 0%, #1b3155 0, #0c1423 44%, #080d17 100%); color: #e8eef9; }
.block-container { max-width: 1500px; padding-top: 2rem; }
.alert-hero { position:relative; overflow:hidden; padding:34px 38px; margin:8px 0 28px; border-radius:28px; background:linear-gradient(115deg,rgba(25,48,78,.98),rgba(14,24,42,.96)); border:1px solid rgba(139,184,245,.28); box-shadow:0 24px 52px rgba(0,0,0,.38),inset 0 1px rgba(255,255,255,.14); transform:perspective(1100px) rotateX(1deg); }
.alert-hero:after { content:''; position:absolute; width:300px; height:300px; right:5%; top:-190px; border-radius:50%; background:#40d9c5; filter:blur(85px); opacity:.2; pointer-events:none; }
.alert-kicker { color:#70e5d0; text-transform:uppercase; letter-spacing:.2em; font-size:.72rem; font-weight:800; }
.alert-hero h1 { margin:9px 0; color:#f4f7ff; font-size:2.35rem; letter-spacing:-.04em; }
.alert-hero p { margin:0; color:#b6c5db; font-size:1rem; }
.metric-card { position:relative; overflow:hidden; min-height:140px; padding:20px 22px; border-radius:22px; background:linear-gradient(145deg,rgba(35,55,84,.96),rgba(14,24,41,.98) 75%); border:1px solid rgba(154,190,239,.22); box-shadow:0 16px 28px rgba(0,0,0,.34),7px 7px 18px rgba(0,0,0,.22),inset 0 1px rgba(255,255,255,.13),inset 0 -1px rgba(87,137,202,.14); transform:perspective(800px) rotateX(2deg); transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease; }
.metric-card:hover { transform:perspective(800px) rotateX(0) translateY(-6px); border-color:rgba(112,229,208,.5); box-shadow:0 23px 36px rgba(0,0,0,.42),inset 0 1px rgba(255,255,255,.2); }
.metric-card:after { content:''; position:absolute; width:130px; height:130px; right:-45px; bottom:-75px; border-radius:50%; background:var(--glow); filter:blur(38px); opacity:.35; }
.metric-label { position:relative; z-index:1; color:#aebdd2; font-size:.78rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; }
.metric-value { position:relative; z-index:1; color:#f5f8ff; font-size:2rem; line-height:1.25; font-weight:800; letter-spacing:-.04em; margin-top:9px; text-shadow:0 2px 14px rgba(117,169,237,.22); }
.metric-icon { position:absolute; z-index:1; right:19px; top:17px; width:36px; height:36px; display:grid; place-items:center; border-radius:12px; background:rgba(255,255,255,.07); font-size:1.1rem; }
[data-testid="stForm"] { background:linear-gradient(145deg,rgba(23,38,60,.94),rgba(13,22,37,.98)); border:1px solid rgba(129,169,220,.22); padding:22px; border-radius:22px; box-shadow:0 18px 38px rgba(0,0,0,.28),inset 0 1px rgba(255,255,255,.08); }
[data-testid="stDataFrame"] { border:1px solid rgba(129,169,220,.2); border-radius:18px; overflow:hidden; box-shadow:0 14px 30px rgba(0,0,0,.24); }
@media (prefers-reduced-motion:reduce) { .metric-card,.metric-card:hover { transition:none; transform:none; } }
</style>
<div class="alert-hero"><div class="alert-kicker">FraudGuard â€¢ Operations center</div><h1>Fraud alert queue</h1><p>Investigate high risk transactions, assign a review status, and keep analyst notes alongside every alert.</p></div>
""", unsafe_allow_html=True)

engine = get_engine()
if engine is None:
    st.error("MySQL is not reachable or schema setup failed. Check the DB_HOST, DB_PORT, DB_USER, DB_PASSWORD and DB_NAME values in `.env`, then restart Streamlit. The app creates the database and tables when the configured MySQL account has permission.")
    with st.expander("Connection setup"):
        st.code("# .env\nDB_HOST=localhost\nDB_PORT=3306\nDB_USER=root\nDB_PASSWORD=your_mysql_password\nDB_NAME=fraud_detection", language="bash")
        st.caption("Make sure the MySQL service is running and that this account can create a database. You can also initialize the schema manually with: mysql -u root -p < sql/schema.sql")
    st.stop()

try:
    alerts_df = fetch_alerts(engine)
except Exception as exc:
    st.error(f"Could not load fraud alerts: {exc}")
    st.stop()

if alerts_df.empty:
    st.info("No fraud alerts recorded yet. Analyze a high risk transaction to create the first alert.")
    st.stop()

total = len(alerts_df)
open_count = int((alerts_df["alert_status"] == "Open").sum())
review_count = int((alerts_df["alert_status"] == "Under Review").sum())
resolved_count = int((alerts_df["alert_status"] == "Resolved").sum())
amount = float(alerts_df.loc[alerts_df["alert_status"] != "Resolved", "transaction_amount"].sum())
card_cols = st.columns(4)
cards = [
    ("Total alerts", f"{total:,}", "â—ˆ", "#6ca8ff"),
    ("Open", f"{open_count:,}", "!", "#ff657d"),
    ("Under review", f"{review_count:,}", "â—·", "#ffc66d"),
    ("Active exposure", f"â‚¹{amount:,.0f}", "â†—", "#56dfc1"),
]
for col, (label, value, icon, glow) in zip(card_cols, cards):
    with col:
        st.markdown(
            f'<div class="metric-card" style="--glow:{glow}"><div class="metric-icon">{icon}</div>'
            f'<div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("### Queue")
statuses = st.multiselect("Show statuses", ["Open", "Under Review", "Resolved"], default=["Open", "Under Review"])
filtered = alerts_df[alerts_df["alert_status"].isin(statuses)] if statuses else alerts_df.iloc[0:0]
st.caption(f"Showing {len(filtered):,} of {total:,} alerts Â· {resolved_count:,} resolved")
columns = ["alert_id", "alert_status", "risk_score", "fraud_probability", "transaction_id", "transaction_amount", "merchant", "merchant_category", "location", "created_at"]
st.dataframe(filtered[columns], use_container_width=True, hide_index=True, column_config={
    "alert_id": st.column_config.NumberColumn("Alert", format="#%d"),
    "alert_status": st.column_config.TextColumn("Status"),
    "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.0f"),
    "fraud_probability": st.column_config.NumberColumn("Fraud probability", format="%.1%"),
    "transaction_amount": st.column_config.NumberColumn("Amount", format="â‚¹%.2f"),
    "created_at": st.column_config.DatetimeColumn("Created", format="D MMM, HH:mm"),
})

st.markdown("### Review an alert")
alert_ids = alerts_df["alert_id"].tolist()
selected_alert = st.selectbox("Choose alert", options=alert_ids, format_func=lambda alert_id: f"Alert #{alert_id} Â· {alerts_df.loc[alerts_df['alert_id'] == alert_id, 'alert_status'].iloc[0]}")
row = alerts_df[alerts_df["alert_id"] == selected_alert].iloc[0]
detail1, detail2, detail3 = st.columns(3)
detail1.caption(f"Transaction **#{row['transaction_id']}** Â· {row['merchant']}")
detail2.caption(f"Risk **{float(row['risk_score']):.0f}/100** Â· {float(row['fraud_probability']):.1%} probability")
detail3.caption(f"{row['location']} Â· {row['payment_method']}")
with st.form("alert_review"):
    new_status = st.selectbox(
        "Investigation status",
        ["Open", "Under Review", "Resolved"],
        index=["Open", "Under Review", "Resolved"].index(row["alert_status"]),
        key=f"alert_status_{selected_alert}",
    )
    analyst_note = st.text_area(
        "Analyst notes",
        value=str(row["analyst_note"] or ""),
        placeholder="Record investigation findings or next stepsâ€¦",
        key=f"alert_note_{selected_alert}",
    )
    submitted = st.form_submit_button("Save review", type="primary")
if submitted:
    update_alert_status(engine, int(selected_alert), new_status, analyst_note)
    st.session_state["alert_review_flash"] = f"Alert #{selected_alert} saved as {new_status}."
    st.rerun()

saved_message = st.session_state.pop("alert_review_flash", None)
if saved_message:
    st.success(saved_message)

