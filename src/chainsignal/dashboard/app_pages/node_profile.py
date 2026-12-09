"""Searchable score, activity, and route history for an individual node."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chainsignal.dashboard.charts import activity_history, score_history
from chainsignal.dashboard.data import load_dashboard
from chainsignal.dashboard.ui import active_cutoff, chart, day_label, download_csv, metric_row, pct

data = load_dashboard()
date = st.session_state.score_date
cutoff = active_cutoff(data)
node_ids = sorted(data.nodes, key=lambda node_id: data.nodes[node_id].name)

st.title("Node profile", anchor=False)
controls = st.columns([1.3, 1], vertical_alignment="bottom")
with controls[0]:
    node_id = st.selectbox(
        "Search ports and chokepoints",
        node_ids,
        index=node_ids.index("port1188") if "port1188" in node_ids else 0,
        format_func=lambda item: data.nodes[item].name,
        key="node",
        bind="query-params",
    )
with controls[1]:
    window = st.segmented_control(
        "History ending on score date",
        [30, 90, 180, "Test window"],
        default=90,
        format_func=lambda days: f"{days} days" if isinstance(days, int) else days,
        key="node_history",
    )

node = data.nodes[node_id]
is_port = node.kind == "port"
units = "Container calls" if is_port else "Container transits"
end = pd.Timestamp(date)
first = pd.Timestamp(data.date_bounds[0])
start = (
    first if window == "Test window" else max(first, end - pd.Timedelta(days=(window or 90) - 1))
)

activity = data.activity.loc[
    data.activity["node_id"].eq(node_id) & data.activity["date"].between(start, end)
].drop(columns="node_id")
scores = data.test.loc[
    data.test["node_id"].eq(node_id) & data.test["date"].between(start, end),
    ["date", "prob", "active_events"],
]
history = activity.merge(scores, on="date", how="outer", validate="one_to_one").sort_values("date")
current = history.loc[history["date"].eq(end)]
on_day = current.iloc[0] if len(current) else pd.Series(dtype=float)
probability = on_day.get("prob")
count = on_day.get("value")

st.header(node.name, anchor=False)
st.caption(f"{node.kind.capitalize()} · {node.country} · {day_label(date)}")
if pd.isna(probability):
    st.badge("Score unavailable for this date", icon=":material/remove:", color="gray")
elif probability >= cutoff:
    st.badge("At or above cutoff", icon=":material/flag:", color="orange")
else:
    st.badge("Below cutoff", icon=":material/check:", color="blue")

metric_row(
    ("Stress probability", pct(probability, 2), "Calibrated probability for the next seven days."),
    (units, f"{count:,.0f}" if pd.notna(count) else "—", "Daily count from the activity panel."),
    (
        "7-day activity ratio",
        pct(on_day.get("ratio_7")),
        "7-day mean divided by the trailing median.",
    ),
    ("Review cutoff", pct(cutoff, 4), "Dashboard policy for alert review."),
)

signal_column, activity_column = st.columns(2, gap="medium")
with signal_column, st.container(border=True):
    st.subheader("Stress probability", anchor=False)
    st.caption(f"Dashed line shows the {pct(cutoff, 4)} review cutoff.")
    if scores["prob"].notna().any():
        chart(score_history(history, cutoff), alt=f"{node.name} probability and cutoff over time")
    else:
        st.info("No held-out scores in this window.")
with activity_column, st.container(border=True):
    st.subheader("Vessel activity", anchor=False)
    st.caption("Processed PortWatch counts and rolling baselines.")
    if activity["value"].notna().any():
        chart(
            activity_history(history, units),
            alt=f"{node.name} vessel activity and rolling averages",
        )
    else:
        st.info("No activity observations in this window.")

with st.container(border=True):
    if is_port:
        st.subheader("Modeled route dependencies", anchor=False)
        st.markdown(
            " → ".join(data.nodes[waypoint].name for waypoint in node.route)
            or "No listed chokepoints"
        )
    else:
        dependent = sorted(port.name for port in data.nodes.values() if node_id in port.route)
        st.subheader(f"{len(dependent)} modeled dependent ports", anchor=False)
        if dependent:
            st.markdown(", ".join(dependent))

if not history.empty:
    export = history.assign(
        node_id=node_id,
        node_name=node.name,
        review_cutoff=cutoff,
        flagged=history["prob"].ge(cutoff).where(history["prob"].notna()),
    )
    download_csv(
        export, label="Download node history CSV", filename=f"chainsignal_{node_id}_{date}.csv"
    )
