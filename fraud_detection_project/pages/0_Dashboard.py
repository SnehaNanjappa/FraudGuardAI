"""FraudGuard AI operations dashboard."""

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database import fetch_alerts, get_engine
from src.predict import load_artifacts
from src.ui_helpers import load_app_data, render_app_theme

render_app_theme()

st.markdown("""
<style>
.block-container { max-width: 1680px; padding-top: 1.25rem; }
.dash-header { display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:4px 2px 22px; }
.dash-title { color:#f6f8ff; font-size:1.75rem; line-height:1.2; font-weight:800; letter-spacing:-.045em; }
.dash-subtitle { color:#828b9c; font-size:.88rem; margin-top:5px; }
.live-pill { display:inline-flex; align-items:center; gap:8px; padding:9px 13px; border-radius:12px; color:#20d5a0; background:rgba(13,127,96,.14); border:1px solid rgba(32,213,160,.17); font-size:.77rem; font-weight:750; white-space:nowrap; }
.live-dot { width:8px; height:8px; background:#20d5a0; border-radius:50%; box-shadow:0 0 12px #20d5a0; }
.panel-title { color:#f0f3fa; font-size:1rem; font-weight:750; margin:0 0 3px; }
.panel-caption { color:#7f899b; font-size:.78rem; margin:0 0 15px; }
.surface { padding:19px 20px 16px; border-radius:18px; background:linear-gradient(145deg,rgba(17,22,34,.98),rgba(12,16,26,.98)); border:1px solid rgba(255,255,255,.065); box-shadow:0 13px 28px rgba(0,0,0,.25),inset 0 1px rgba(255,255,255,.035); }
.alert-card { padding:21px; border-radius:18px; background:radial-gradient(circle at 100% 0,rgba(255,48,92,.2),transparent 43%),linear-gradient(145deg,#28131f,#17121b 68%,#11141c); border:1px solid rgba(255,61,95,.38); box-shadow:0 13px 32px rgba(0,0,0,.29),0 0 28px rgba(255,37,83,.08),inset 0 1px rgba(255,255,255,.07); }
.alert-eyebrow { color:#ff7893; text-transform:uppercase; letter-spacing:.14em; font-size:.68rem; font-weight:800; }
.alert-head { color:#fff1f4; font-size:1.38rem; font-weight:800; margin:7px 0 3px; }
.alert-meta { color:#aa9ca4; font-size:.82rem; margin-bottom:15px; }
.alert-line { display:flex; justify-content:space-between; gap:12px; padding:8px 0; color:#b6aab1; font-size:.83rem; border-top:1px solid rgba(255,255,255,.06); }
.alert-line strong { color:#f5edf0; text-align:right; }
.risk-score { color:#ff647e !important; font-size:1.05rem; }
.location-row { display:flex; align-items:center; gap:10px; padding:10px 0; border-bottom:1px solid rgba(255,255,255,.055); }
.location-row:last-child { border-bottom:0; }
.location-name { flex:1; color:#e2e6ef; font-size:.82rem; }
.location-count { color:#747f91; font-size:.72rem; }
.location-rate { font-weight:800; font-size:.84rem; }
.recent-row { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:10px 0; border-bottom:1px solid rgba(255,255,255,.055); }
.recent-row:last-child { border:0; }
.recent-id { color:#e7eaf1; font-size:.8rem; font-weight:700; }
.recent-detail { color:#747f91; font-size:.72rem; margin-top:3px; }
.recent-amount { color:#eef1f7; font-size:.82rem; font-weight:750; white-space:nowrap; }
[data-testid="stPlotlyChart"] { background:transparent; border:0; box-shadow:none; }
[data-testid="stRadio"] [role="radiogroup"] { gap:4px; }
@media (max-width:800px) { .dash-header { align-items:flex-start; flex-direction:column; } .dash-title { font-size:1.5rem; } }
</style>
""", unsafe_allow_html=True)

header_left, header_right = st.columns([5, 1])
with header_left:
    st.markdown(
        '<div class="dash-header"><div><div class="dash-title">Fraud Analytics</div>'
        '<div class="dash-subtitle">Transaction monitoring, risk signals and model performance</div></div></div>',
        unsafe_allow_html=True,
    )

df, _ = load_app_data()
engine = get_engine()
alerts_df = pd.DataFrame()
if engine is not None:
    try:
        alerts_df = fetch_alerts(engine)
    except Exception:
        alerts_df = pd.DataFrame()

with header_right:
    st.markdown(
        '<div style="text-align:right;padding-top:4px"><span class="live-pill">'
        f'<span class="live-dot"></span>{"SYSTEM ACTIVE" if engine else "LOCAL DATA"}'
        '</span></div>',
        unsafe_allow_html=True,
    )

if df.empty:
    st.warning("No transaction data is available. Check the database or demo dataset configuration.")
    st.stop()

df = df.copy()
df["transaction_time"] = pd.to_datetime(df["transaction_time"], errors="coerce")
df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)
df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce").fillna(0)
df = df.dropna(subset=["transaction_time"])
latest_time = df["transaction_time"].max()

filter_col, note_col = st.columns([1, 4])
with filter_col:
    period = st.radio("Time range", ["24H", "7D", "30D", "All"], index=2, horizontal=True, label_visibility="collapsed")
period_days = {"24H": 1, "7D": 7, "30D": 30, "All": None}[period]
window_df = df if period_days is None else df[df["transaction_time"] >= latest_time - pd.Timedelta(days=period_days)]
with note_col:
    st.caption(f"Showing {len(window_df):,} transactions Â· selected window ends {latest_time:%d %b %Y} (dataset time)")

fraud_mask = window_df["is_fraud"] == 1
total_txns = len(window_df)
fraud_txns = int(fraud_mask.sum())
legit_txns = total_txns - fraud_txns
fraud_rate = (fraud_txns / total_txns * 100) if total_txns else 0
active_alerts = int(alerts_df["alert_status"].isin(["Open", "Under Review"]).sum()) if not alerts_df.empty else 0

kpi_cols = st.columns(5)
kpis = [
    ("Transactions", f"{total_txns:,}", "â—«", "#4b8dff"),
    ("Fraud labels", f"{fraud_txns:,}", "âš ", "#ff4569"),
    ("Legitimate", f"{legit_txns:,}", "âœ“", "#21cfa0"),
    ("Fraud rate", f"{fraud_rate:.2f}%", "â—‰", "#ff9d3d"),
    ("Active alerts", f"{active_alerts:,}", "â™¢", "#a66bff"),
]
for col, (label, value, icon, color) in zip(kpi_cols, kpis):
    with col:
        st.markdown(
            f'<div class="metric-card" style="--glow:{color};min-height:125px">'
            f'<div class="metric-icon">{icon}</div><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
trend_col, location_col, alert_col = st.columns([5, 2.5, 2.6], gap="medium")

with trend_col:
    st.markdown('<div class="panel-title">Detection timeline</div><div class="panel-caption">Fraud-labeled vs legitimate transactions</div>', unsafe_allow_html=True)
    if total_txns:
        timeline = window_df.assign(
            date=window_df["transaction_time"].dt.floor("D"),
            Status=window_df["is_fraud"].map({0: "Legitimate", 1: "Fraud-labeled"}),
        ).groupby(["date", "Status"]).size().reset_index(name="Transactions")
        timeline_fig = px.line(
            timeline, x="date", y="Transactions", color="Status",
            color_discrete_map={"Legitimate": "#3478f6", "Fraud-labeled": "#f23d68"},
            line_group="Status", line_shape="spline", template="plotly_dark",
        )
        timeline_fig.update_layout(
            height=330, margin=dict(l=8, r=8, t=8, b=8),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=1.12, x=0.01),
            xaxis_title=None, yaxis_title=None, hovermode="x unified",
            font=dict(color="#aab3c2", size=11),
        )
        timeline_fig.update_xaxes(showgrid=False, zeroline=False)
        timeline_fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False)
        st.plotly_chart(timeline_fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("No transactions fall in this time range.")

with location_col:
    st.markdown('<div class="panel-title">High-risk origins</div><div class="panel-caption">Locations ranked by fraud labels</div>', unsafe_allow_html=True)
    if fraud_txns:
        place = window_df.groupby("location", dropna=False)["is_fraud"].agg(["count", "sum", "mean"]).reset_index()
        place = place[place["sum"] > 0].sort_values(["sum", "mean"], ascending=False).head(5)
        max_fraud = max(int(place["sum"].max()), 1)
        for _, row in place.iterrows():
            name = html.escape(str(row["location"] or "Unknown"))
            color = "#ff4d70" if float(row["mean"]) >= 0.05 else "#ffb14f"
            st.markdown(
                f'<div class="location-row"><div class="location-name">{name}</div>'
                f'<div class="location-count">{int(row["sum"])} flagged</div>'
                f'<div class="location-rate" style="color:{color}">{float(row["mean"]):.1%}</div></div>',
                unsafe_allow_html=True,
            )
        st.caption("Rates use available dataset labels; they are not live origin risk predictions.")
    else:
        st.info("No fraud-labeled transactions in this range.")

with alert_col:
    st.markdown('<div class="panel-title">Latest alert</div><div class="panel-caption">MySQL investigation queue</div>', unsafe_allow_html=True)
    if not alerts_df.empty:
        latest_alert = alerts_df.sort_values("created_at", ascending=False).iloc[0]
        risk_value = float(latest_alert["risk_score"])
        merchant = html.escape(str(latest_alert["merchant"] or "Unknown merchant"))
        location = html.escape(str(latest_alert["location"] or "Unknown"))
        st.markdown(
            f'<div class="alert-card"><div class="alert-eyebrow">âš  &nbsp; Fraud alert Â· #{int(latest_alert["alert_id"])}</div>'
            f'<div class="alert-head">{html.escape(str(latest_alert["alert_status"]))}</div>'
            f'<div class="alert-meta">Transaction #{int(latest_alert["transaction_id"])} Â· {merchant}</div>'
            f'<div class="alert-line"><span>Amount</span><strong>â‚¹{float(latest_alert["transaction_amount"]):,.2f}</strong></div>'
            f'<div class="alert-line"><span>Location</span><strong>{location}</strong></div>'
            f'<div class="alert-line"><span>Risk score</span><strong class="risk-score">{risk_value:.0f}/100</strong></div></div>',
            unsafe_allow_html=True,
        )
        st.page_link("pages/4_Fraud_Alerts.py", label="Open investigation queue")
    else:
        st.markdown('<div class="alert-card"><div class="alert-eyebrow">QUEUE CLEAR</div><div class="alert-head">No alerts yet</div><div class="alert-meta">Analyze a transaction to create a risk alert for review.</div></div>', unsafe_allow_html=True)
        st.page_link("pages/1_Transactions.py", label="Analyze a transaction")

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
pattern_col, model_col, recent_col = st.columns([4, 3, 3], gap="medium")

with pattern_col:
    st.markdown('<div class="panel-title">Fraud by pattern</div><div class="panel-caption">Labeled fraud amount by merchant category</div>', unsafe_allow_html=True)
    patterns = window_df[fraud_mask].groupby("merchant_category")["transaction_amount"].agg(["sum", "count"]).reset_index().sort_values("sum", ascending=True).tail(6)
    if not patterns.empty:
        pattern_fig = px.bar(
            patterns, x="sum", y="merchant_category", orientation="h", text="count",
            color="sum", color_continuous_scale=[[0, "#a63556"], [1, "#ff4569"]],
            labels={"sum": "Fraud-labeled value (â‚¹)", "merchant_category": "", "count": "Transactions"},
            template="plotly_dark",
        )
        pattern_fig.update_traces(marker_line_width=0, texttemplate="%{text} txns", textposition="outside", cliponaxis=False)
        pattern_fig.update_layout(height=260, margin=dict(l=5,r=42,t=4,b=4), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False, coloraxis_showscale=False, font=dict(color="#aab3c2",size=10), xaxis_title=None, yaxis_title=None)
        pattern_fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,.06)")
        pattern_fig.update_yaxes(showgrid=False)
        st.plotly_chart(pattern_fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("No fraud-labeled transactions in this range.")

with model_col:
    st.markdown('<div class="panel-title">ML model health</div><div class="panel-caption">Held-out evaluation metrics</div>', unsafe_allow_html=True)
    try:
        _, _, model_metrics = load_artifacts()
        metric_values = [
            ("Precision", model_metrics.get("precision")),
            ("Recall", model_metrics.get("recall")),
            ("F1 score", model_metrics.get("f1_score")),
            ("PR-AUC", model_metrics.get("pr_auc")),
        ]
        metric_cols = st.columns(2)
        for col, (label, value) in zip(metric_cols * 2, metric_values):
            with col:
                text = f"{float(value):.1%}" if value is not None else "N/A"
                st.metric(label, text)
        st.caption(f"Model: {model_metrics.get('model_name', 'Random Forest')} Â· threshold {model_metrics.get('threshold', 'N/A')}")
    except FileNotFoundError:
        st.warning("Model artifacts are missing. Run `python -m src.train_model` to train the model.")

with recent_col:
    st.markdown('<div class="panel-title">Recent alerts</div><div class="panel-caption">Most recently created investigation items</div>', unsafe_allow_html=True)
    if not alerts_df.empty:
        recent = alerts_df.sort_values("created_at", ascending=False).head(5)
        for _, alert in recent.iterrows():
            status_color = "#ff5573" if alert["alert_status"] == "Open" else "#ffb84d" if alert["alert_status"] == "Under Review" else "#27ce9d"
            st.markdown(
                f'<div class="recent-row"><div><div class="recent-id" style="color:{status_color}">â— &nbsp; #{int(alert["alert_id"])} Â· {html.escape(str(alert["alert_status"]))}</div>'
                f'<div class="recent-detail">Txn #{int(alert["transaction_id"])} Â· risk {float(alert["risk_score"]):.0f}</div></div>'
                f'<div class="recent-amount">â‚¹{float(alert["transaction_amount"]):,.0f}</div></div>',
                unsafe_allow_html=True,
            )
        st.page_link("pages/4_Fraud_Alerts.py", label="View all alerts")
    else:
        st.caption("Alert records will appear here after high-risk transactions are analyzed.")



