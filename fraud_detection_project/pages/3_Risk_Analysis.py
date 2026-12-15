"""Risk analysis and model evaluation page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.predict import load_artifacts
from src.ui_helpers import render_app_theme

render_app_theme()
st.title("Risk Analysis")
st.caption("Review held-out model performance and the signals that influence its predictions.")

try:
    _, _, metrics = load_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.markdown("### Model performance · held-out test set")
kpi_cols = st.columns(4)
for col, label, key in zip(
    kpi_cols,
    ["Precision", "Recall", "F1 score", "PR-AUC"],
    ["precision", "recall", "f1_score", "pr_auc"],
):
    col.metric(label, f"{float(metrics.get(key, 0)):.1%}")

st.caption(
    f"Split: {metrics.get('split_method', 'N/A')}  ·  "
    f"Decision threshold: {metrics.get('threshold', 'N/A')}  ·  "
    f"Dataset fraud rate: {float(metrics.get('fraud_rate', 0)):.2%}"
)

st.markdown("""
<style>
.analysis-panel { min-height:410px; padding:22px; border-radius:20px; background:linear-gradient(145deg,rgba(18,27,43,.96),rgba(11,17,28,.98)); border:1px solid rgba(141,171,217,.14); box-shadow:0 16px 32px rgba(0,0,0,.3),inset 0 1px rgba(255,255,255,.055); }
.analysis-panel-title { color:#f2f5fb; font-size:1.02rem; font-weight:780; }
.analysis-panel-subtitle { color:#8591a4; font-size:.78rem; margin:5px 0 18px; }
.cm-axis-top { display:grid; grid-template-columns:100px 1fr 1fr; gap:8px; margin-bottom:8px; color:#818da1; font-size:.69rem; text-align:center; }
.cm-row { display:grid; grid-template-columns:100px 1fr 1fr; gap:8px; margin-bottom:8px; align-items:stretch; }
.cm-row-label { display:flex; align-items:center; color:#a7b1c2; font-size:.75rem; font-weight:650; }
.cm-cell { min-height:112px; display:flex; flex-direction:column; justify-content:center; align-items:center; border-radius:14px; border:1px solid rgba(255,255,255,.08); box-shadow:inset 0 1px rgba(255,255,255,.08); }
.cm-cell-label { color:rgba(255,255,255,.77); font-size:.72rem; text-align:center; }
.cm-cell-value { color:#fff; font-size:1.7rem; line-height:1.2; font-weight:850; margin-top:6px; }
.cm-tn { background:linear-gradient(145deg,rgba(26,145,112,.3),rgba(13,70,66,.28)); }
.cm-fp { background:linear-gradient(145deg,rgba(199,139,46,.28),rgba(100,66,20,.25)); }
.cm-fn { background:linear-gradient(145deg,rgba(208,68,91,.32),rgba(104,25,46,.25)); }
.cm-tp { background:linear-gradient(145deg,rgba(46,113,211,.34),rgba(23,52,111,.3)); }
.matrix-note { color:#737f92; font-size:.69rem; margin-top:10px; }
[data-testid="stVerticalBlockBorderWrapper"] { background:linear-gradient(145deg,rgba(18,27,43,.96),rgba(11,17,28,.98)); border:1px solid rgba(141,171,217,.14); border-radius:20px; box-shadow:0 16px 32px rgba(0,0,0,.3),inset 0 1px rgba(255,255,255,.055); }
@media (max-width:650px) { .cm-axis-top,.cm-row { grid-template-columns:72px 1fr 1fr; gap:5px; } .cm-row-label,.cm-cell-label { font-size:.65rem; } .cm-cell { min-height:90px; } }
</style>
""", unsafe_allow_html=True)

left, right = st.columns([1, 1.2], gap="large")

with left:
    with st.container(border=True):
        st.markdown(
            '<div class="analysis-panel-title">Confusion matrix</div>'
            '<div class="analysis-panel-subtitle">How the model classified the held-out transactions</div>',
            unsafe_allow_html=True,
        )
        cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
        tn, fp = int(cm[0][0]), int(cm[0][1])
        fn, tp = int(cm[1][0]), int(cm[1][1])
        st.markdown(
            f'<div class="cm-axis-top"><span></span><span>Predicted legitimate</span><span>Predicted fraud</span></div>'
            f'<div class="cm-row"><div class="cm-row-label">Actual legitimate</div>'
            f'<div class="cm-cell cm-tn"><div class="cm-cell-label">Correctly cleared</div><div class="cm-cell-value">{tn:,}</div></div>'
            f'<div class="cm-cell cm-fp"><div class="cm-cell-label">False alarm</div><div class="cm-cell-value">{fp:,}</div></div></div>'
            f'<div class="cm-row"><div class="cm-row-label">Actual fraud</div>'
            f'<div class="cm-cell cm-fn"><div class="cm-cell-label">Missed fraud</div><div class="cm-cell-value">{fn:,}</div></div>'
            f'<div class="cm-cell cm-tp"><div class="cm-cell-label">Fraud detected</div><div class="cm-cell-value">{tp:,}</div></div></div>'
            '<div class="matrix-note">Rows show the actual class; columns show the model prediction.</div>',
            unsafe_allow_html=True,
        )

with right:
    with st.container(border=True):
        st.markdown(
            '<div class="analysis-panel-title">Top model signals</div>'
            '<div class="analysis-panel-subtitle">Relative feature importance from the Random Forest model</div>',
            unsafe_allow_html=True,
        )
        top_feats = metrics.get("top_features", [])
        if top_feats:
            feat_df = pd.DataFrame(top_feats)
            feat_df["importance"] = pd.to_numeric(feat_df["importance"], errors="coerce").fillna(0)
            feat_df["Feature"] = (
                feat_df["feature"].astype(str)
                .str.replace(r"^(num|cat)__", "", regex=True)
                .str.replace("_", " ", regex=False)
                .str.strip().str.title()
            )
            feat_df = feat_df.nlargest(8, "importance").sort_values("importance", ascending=True)
            feat_df["Importance"] = feat_df["importance"] * 100
            colors = ["#4c83df"] * max(len(feat_df) - 1, 0) + ["#45d4b3"]
            fig = px.bar(feat_df, x="Importance", y="Feature", orientation="h", template="plotly_dark")
            fig.update_traces(
                marker_color=colors, marker_line_width=0,
                texttemplate="%{x:.1f}%", textposition="outside", cliponaxis=False,
            )
            max_importance = max(float(feat_df["Importance"].max()), 1)
            fig.update_layout(
                height=340, margin=dict(l=8, r=48, t=4, b=4),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False, xaxis_title=None, yaxis_title=None,
                font=dict(color="#aeb9ca", size=11),
            )
            fig.update_xaxes(range=[0, max_importance * 1.23], showgrid=True, gridcolor="rgba(255,255,255,.06)", ticksuffix="%")
            fig.update_yaxes(showgrid=False, automargin=True)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No feature importance data is available.")
