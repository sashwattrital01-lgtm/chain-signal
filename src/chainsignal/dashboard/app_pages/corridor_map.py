"""Interactive geography and scored-node drill-down."""

from __future__ import annotations

import streamlit as st

from chainsignal.dashboard.charts import corridor_map
from chainsignal.dashboard.data import corridor_snapshot, load_dashboard
from chainsignal.dashboard.ui import (
    active_cutoff,
    chart,
    day_label,
    download_csv,
    node_link,
    pct,
    score_table,
)

data = load_dashboard()
date = st.session_state.score_date
cutoff = active_cutoff(data)
snapshot = corridor_snapshot(data, date, cutoff)

st.title("Corridor map", anchor=False)
st.caption(f"Historical scores on {day_label(date)} · Review cutoff {pct(cutoff, 4)}")

filters = st.columns([1, 1], vertical_alignment="bottom")
with filters[0]:
    kind = st.segmented_control(
        "Node type",
        ["All nodes", "Ports", "Chokepoints"],
        default="All nodes",
        key="map_kind",
    )
with filters[1]:
    status = st.selectbox(
        "Score status",
        ["All scores", "At or above cutoff", "Below cutoff", "No score"],
        key="map_status",
    )
if kind in {"Ports", "Chokepoints"}:
    snapshot = snapshot.loc[
        snapshot["kind"].eq({"Ports": "port", "Chokepoints": "chokepoint"}[kind])
    ]
if status != "All scores":
    snapshot = snapshot.loc[snapshot["status"].eq(status)]

if snapshot.empty:
    st.info("Choose different filters or a different score date.", title="No matching nodes")
    st.stop()

map_column, ranked = st.columns([2.2, 1], gap="medium")
with map_column, st.container(border=True):
    chart(
        corridor_map(snapshot, height=445),
        alt="Filtered corridor map with circular port markers and diamond chokepoint markers",
        map_view=True,
    )
    st.caption(
        "Circles mark ports. Diamonds mark chokepoints. The dotted line is a schematic lane."
    )
with ranked, st.container(border=True):
    st.subheader(f"{len(snapshot)} matching nodes", anchor=False)
    score_table(snapshot, height=280)
    selected = st.selectbox(
        "Inspect a node",
        snapshot["node_id"].tolist(),
        format_func=lambda node_id: data.nodes[node_id].name,
        key="map_node",
    )
    node_link(data.nodes[selected].name)

export = snapshot.drop(columns="flagged").assign(score_date=date, review_cutoff=cutoff)
download_csv(export, label="Download snapshot CSV", filename=f"chainsignal_scores_{date}.csv")
st.caption("Vessel activity scores from IMF PortWatch features. Basemap made with Natural Earth.")
