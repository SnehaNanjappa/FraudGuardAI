"""Shared UI helpers for loading data, checking DB status, and styling."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_dataset
from src.database import fetch_transactions, get_engine, seed_database


def render_app_theme() -> None:
    """Apply the shared modern, dimensional theme across every Streamlit page."""
    px.defaults.template = "plotly_dark"
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        #MainMenu, [data-testid="stToolbar"], [data-testid="stAppDeployButton"] { display:none !important; }
        .stApp { background: radial-gradient(ellipse at 12% -8%, #1b3153 0, #0d1728 38%, #080e18 78%); color:#e8eef9; }
        .block-container { max-width:1500px; padding-top:2rem; padding-bottom:3rem; }
        h1,h2,h3 { color:#f3f7ff !important; letter-spacing:-.035em; }
        h1 { font-weight:800 !important; }
        [data-testid="stMetric"] { position:relative; overflow:hidden; min-height:128px; padding:20px 22px; border-radius:22px; background:linear-gradient(145deg,rgba(35,55,84,.96),rgba(14,24,41,.98) 76%); border:1px solid rgba(154,190,239,.2); box-shadow:0 16px 30px rgba(0,0,0,.34),7px 7px 18px rgba(0,0,0,.2),inset 0 1px rgba(255,255,255,.13),inset 0 -1px rgba(87,137,202,.14); transform:perspective(850px) rotateX(2deg); transition:transform .22s ease,box-shadow .22s ease,border-color .22s ease; }
        [data-testid="stMetric"]:hover { transform:perspective(850px) rotateX(0) translateY(-5px); border-color:rgba(112,229,208,.48); box-shadow:0 23px 38px rgba(0,0,0,.42),inset 0 1px rgba(255,255,255,.18); }
        [data-testid="stMetric"]:after { content:''; position:absolute; width:125px; height:125px; right:-50px; bottom:-82px; border-radius:50%; background:#53d9cf; filter:blur(40px); opacity:.2; pointer-events:none; }
        [data-testid="stMetricLabel"] { color:#aebdd2 !important; font-weight:700; }
        [data-testid="stMetricValue"] { color:#f5f8ff !important; font-weight:800; letter-spacing:-.04em; text-shadow:0 2px 14px rgba(117,169,237,.2); }
        .metric-card { position:relative; overflow:hidden; min-height:122px; padding:19px 20px; border-radius:19px; background:linear-gradient(145deg,rgba(25,35,55,.98),rgba(13,18,29,.99) 75%); border:1px solid rgba(150,177,220,.13); box-shadow:0 14px 26px rgba(0,0,0,.3),inset 0 1px rgba(255,255,255,.065); transform:perspective(800px) rotateX(2deg); transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease; }
        .metric-card:hover { transform:perspective(800px) rotateX(0) translateY(-5px); border-color:color-mix(in srgb,var(--glow) 52%,transparent); box-shadow:0 21px 34px rgba(0,0,0,.4),inset 0 1px rgba(255,255,255,.1); }
        .metric-card:after { content:''; position:absolute; width:105px; height:105px; right:-48px; bottom:-68px; border-radius:50%; background:var(--glow); filter:blur(34px); opacity:.32; }
        .metric-label { position:relative; z-index:1; color:#8d98aa; font-size:.73rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
        .metric-value { position:relative; z-index:1; color:#f4f6fc; font-size:1.8rem; line-height:1.3; font-weight:800; letter-spacing:-.045em; margin-top:10px; text-shadow:0 2px 14px rgba(117,169,237,.16); }
        .metric-icon { position:absolute; z-index:1; right:16px; top:15px; width:34px; height:34px; display:grid; place-items:center; border-radius:11px; color:var(--glow); background:color-mix(in srgb,var(--glow) 14%,transparent); font-size:1.05rem; }
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { overflow:hidden; border:1px solid rgba(129,169,220,.18); border-radius:18px; background:rgba(18,29,46,.72); box-shadow:0 14px 30px rgba(0,0,0,.24),inset 0 1px rgba(255,255,255,.06); }
        [data-testid="stForm"], [data-testid="stExpander"] { border:1px solid rgba(129,169,220,.18); border-radius:18px; background:linear-gradient(145deg,rgba(23,38,60,.76),rgba(13,22,37,.88)); box-shadow:0 12px 26px rgba(0,0,0,.18); }
        [data-testid="stSidebar"] { background:linear-gradient(180deg,#111f33,#0b1320 70%); border-right:1px solid rgba(129,169,220,.14); }
        [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button { border-radius:12px; transition:transform .18s ease,box-shadow .18s ease; }
        [data-testid="stButton"] button:hover, [data-testid="stFormSubmitButton"] button:hover { transform:translateY(-2px); box-shadow:0 9px 20px rgba(52,132,199,.24); }
        @media (prefers-reduced-motion:reduce) { [data-testid="stMetric"], [data-testid="stMetric"]:hover, .metric-card,.metric-card:hover,[data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button { transition:none; transform:none; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_app_data() -> tuple[pd.DataFrame, str]:
    """Load transactions from MySQL if available, otherwise from local synthetic demo CSV."""
    engine = get_engine()
    if engine is not None:
        try:
            df = fetch_transactions(engine, limit=5000)
            if df.empty:
                demo_df = load_dataset()
                seed_database(engine, demo_df)
                df = fetch_transactions(engine, limit=5000)
            return df, "MySQL (fraud_detection)"
        except Exception:
            pass

    df = load_dataset()
    return df, "Local Synthetic Demo CSV (MySQL not connected)"


