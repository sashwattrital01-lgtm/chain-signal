"""Held-out model metrics, calibration, and provenance."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chainsignal.config import project_root
from chainsignal.dashboard.charts import style
from chainsignal.dashboard.data import load_dashboard
from chainsignal.dashboard.ui import AMBER, BLUE, UNAVAILABLE, chart, metric_row, pct, test_window

data = load_dashboard()
test = data.champion_metrics
st.title("Model evidence", anchor=False)
st.caption(f"{data.metadata['champion']} · Held-out test · {test_window(data)}")
metric_row(
    ("PR-AUC", f"{test['pr_auc']:.3f}", "Average precision over the held-out test."),
    ("ROC-AUC", f"{test['roc_auc']:.3f}", "Ranking performance over all score thresholds."),
    ("Calibration error", pct(test["ece"], 2), "Quantile-binned expected calibration error."),
    (
        "Stress base rate",
        pct(test["prevalence"], 2),
        "Positive labels divided by held-out node-days.",
    ),
)

left, right = st.columns(2, gap="medium")
with left, st.container(border=True):
    st.subheader("Precision and recall", anchor=False)
    curve = data.pr_curve
    pr = go.Figure(
        go.Scatter(
            x=curve["recall"],
            y=curve["precision"],
            name="Model",
            line={"color": BLUE, "width": 2.6},
            hovertemplate="Recall %{x:.1%}<br>Precision %{y:.1%}<extra></extra>",
        )
    )
    pr.add_hline(y=test["prevalence"], line={"color": AMBER, "dash": "dash"})
    pr.update_layout(showlegend=False, hovermode="closest")
    pr.update_xaxes(title="Recall", tickformat=".0%", range=[0, 1.02])
    pr.update_yaxes(title="Precision", tickformat=".0%", range=[0, 1.02])
    chart(style(pr, height=290), alt="Held-out precision–recall curve and positive-label base rate")
    st.caption(f"Dashed line shows the {pct(test['prevalence'], 2)} stress base rate.")

with right, st.container(border=True):
    st.subheader("Calibration", anchor=False)
    bins = pd.qcut(data.test["prob"], 10, duplicates="drop")
    calibration = data.test.groupby(bins, observed=True).agg(
        predicted=("prob", "mean"), observed=("label", "mean"), count=("label", "size")
    )
    limit = max(0.2, calibration[["predicted", "observed"]].max().max() * 1.12)
    reliability = go.Figure(
        go.Scatter(
            x=[0, limit],
            y=[0, limit],
            name="Perfect calibration",
            line={"color": UNAVAILABLE, "dash": "dash"},
            hoverinfo="skip",
        )
    )
    reliability.add_scatter(
        x=calibration["predicted"],
        y=calibration["observed"],
        customdata=calibration["count"],
        name="Score bins",
        mode="markers+lines",
        line={"color": BLUE, "width": 2.2},
        marker={"size": 8},
        hovertemplate=(
            "Predicted %{x:.1%}<br>Observed %{y:.1%}<br>%{customdata:,} node-days<extra></extra>"
        ),
    )
    reliability.update_xaxes(title="Mean predicted probability", tickformat=".0%", range=[0, limit])
    reliability.update_yaxes(title="Observed label rate", tickformat=".0%", range=[0, limit])
    chart(
        style(reliability, height=290),
        alt="Average predicted and observed stress rates in held-out score bins",
    )
    st.caption(f"Brier score {test['brier']:.4f}. Tied probability bins are combined.")

st.subheader("Feature ablations", anchor=False)
metrics = data.metrics
ablation = metrics.loc[
    metrics["split"].eq("test")
    & (metrics["model"].str.startswith("Ablation") | metrics["model"].eq(data.metadata["champion"]))
]
st.dataframe(
    ablation[["model", "pr_auc", "roc_auc", "brier", "ece", "precision", "recall"]],
    hide_index=True,
    column_config={
        "model": "Variant",
        "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
        "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
        "brier": st.column_config.NumberColumn("Brier", format="%.4f"),
        "ece": st.column_config.NumberColumn("Calibration error", format="percent"),
        "precision": st.column_config.NumberColumn("Precision", format="percent"),
        "recall": st.column_config.NumberColumn("Recall", format="percent"),
    },
    alt="Held-out model scores and metrics for the published feature ablations",
)
st.caption("Precision and recall use each variant’s published cutoff.")

with st.container(border=True):
    st.subheader("Top positive permutation importances", anchor=False)
    positive = data.importance.loc[data.importance["importance_mean"].gt(0)].nlargest(
        10, "importance_mean"
    )
    importance = go.Figure(
        go.Bar(
            x=positive["importance_mean"][::-1],
            y=positive["feature"][::-1],
            orientation="h",
            marker_color=BLUE,
            hovertemplate="%{y}<br>%{x:.4f}<extra></extra>",
        )
    )
    importance.update_xaxes(title="Drop in average precision after permutation")
    chart(
        style(importance, height=335),
        alt="Largest positive feature permutation effects on average precision",
    )

st.subheader("Validation and sources", anchor=False)
splits = data.config["splits"]
st.markdown(
    f"Training through **{splits['train_end']}** · Calibration through **{splits['calib_end']}** · "
    f"Policy selection through **{splits['valid_end']}** · "
    f"Held-out evaluation over **{len(data.test):,} node-days**."
)
st.caption(
    "PortWatch tracks vessel calls and transits. Booking volumes, TEU, service schedules, "
    "and inventory outcomes are outside the observed dataset."
)
with st.container(horizontal=True):
    st.link_button("IMF PortWatch", "https://portwatch.imf.org/", icon=":material/open_in_new:")
    st.link_button(
        "Wikimedia Pageviews",
        "https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html",
        icon=":material/open_in_new:",
    )
    report = project_root() / "reports" / "executive_report.pdf"
    if report.is_file():
        st.download_button(
            "Download executive report",
            report.read_bytes(),
            report.name,
            mime="application/pdf",
            icon=":material/download:",
            on_click="ignore",
        )
