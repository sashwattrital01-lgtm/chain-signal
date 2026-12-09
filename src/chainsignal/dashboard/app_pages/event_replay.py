"""Compare published prequential event replays."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from chainsignal.dashboard.charts import style
from chainsignal.dashboard.data import load_dashboard
from chainsignal.dashboard.ui import (
    AMBER,
    BLUE,
    TEAL,
    chart,
    day_label,
    download_csv,
    metric_row,
    pct,
)


def days_label(value: float) -> str:
    if pd.isna(value):
        return "—"
    days = int(value)
    return f"{days} day{'s' if days != 1 else ''}"


data = load_dashboard()
st.title("Event replay", anchor=False)
st.caption(
    "Published replays of Suez, Shanghai, and the Red Sea. Each model uses its own historical cutoff."
)

event_names = data.event_value.set_index("event_id")["event_name"].to_dict()
event_ids = list(event_names)
event_results = data.event_summary.loc[data.event_summary["kind"].eq("corridor")].set_index(
    "event_id"
)
event_controls = st.columns(2, vertical_alignment="bottom")
event_id = event_controls[0].selectbox(
    "Historical event",
    event_ids,
    format_func=event_names.__getitem__,
    key="replay_event",
    index=event_ids.index("shanghai-2022") if "shanghai-2022" in event_names else 0,
)
summary = data.event_summary.loc[
    data.event_summary["event_id"].eq(event_id) & data.event_summary["kind"].ne("corridor")
].set_index("node_id")
event_scores = data.events.loc[data.events["event_id"].eq(event_id)]
score_nodes = event_scores.drop_duplicates("node_id").set_index("node_id")["node_name"].to_dict()
event_node_ids = [node_id for node_id in summary.index if node_id in score_nodes]
context_ids = sorted(score_nodes.keys() - summary.index, key=score_nodes.__getitem__)
node_id = event_controls[1].selectbox(
    "Replay node",
    [*event_node_ids, *context_ids],
    format_func=lambda node_id: (
        score_nodes[node_id] + (" · Event node" if node_id in summary.index else "")
    ),
    key=f"replay_node_{event_id}",
)
frame = event_scores.loc[event_scores["node_id"].eq(node_id)].sort_values("date")
corridor = event_results.loc[event_id]
start, end = pd.Timestamp(corridor["event_start"]), pd.Timestamp(corridor["event_end"])
cutoff = float(corridor["threshold"])
event_window = frame.loc[frame["date"].between(start, end)]
alerts_in_window = event_window.loc[event_window["alert"].eq(1)]
first_alert = alerts_in_window["date"].min()
latency = (first_alert - start).days if pd.notna(first_alert) else float("nan")
outcome = "Detected" if corridor["detected"] else "Missed"

st.header(event_names[event_id], anchor=False)
st.caption(f"{day_label(start.date())} – {day_label(end.date())} · {score_nodes[node_id]}")
st.badge(
    f"Published corridor outcome · {outcome.lower()}",
    color="green" if corridor["detected"] else "orange",
    icon=":material/check_circle:" if corridor["detected"] else ":material/schedule:",
)
metric_row(
    ("Replay cutoff", pct(cutoff, 2), "Cutoff selected for this event's replay model."),
    (
        "Peak in event",
        pct(event_window["prob"].max(), 2),
        "Peak probability for the selected node.",
    ),
    (
        "First in-event alert",
        day_label(first_alert.date()) if pd.notna(first_alert) else "—",
        "First alert during the event dates.",
    ),
    (
        "Detection latency",
        days_label(latency),
        "Days from onset to this node's first in-event alert.",
    ),
)

with st.container(border=True):
    st.subheader("Replay timeline", anchor=False)
    st.caption("Shading marks the event window. The dotted orange line marks the replay cutoff.")
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["ratio_7"],
            name="7-day activity ratio",
            line={"color": TEAL, "width": 2.2},
            hovertemplate="%{y:.1%}<extra>Activity ratio</extra>",
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["prob"],
            name="Stress probability",
            line={"color": BLUE, "width": 2.5},
            hovertemplate="%{y:.1%}<extra>Stress probability</extra>",
        ),
        secondary_y=True,
    )
    alerts = frame.loc[frame["alert"].eq(1)]
    if not alerts.empty:
        figure.add_trace(
            go.Scatter(
                x=alerts["date"],
                y=alerts["prob"],
                mode="markers",
                name="Alert",
                marker={"color": AMBER, "size": 7},
                hoverinfo="skip",
            ),
            secondary_y=True,
        )
    figure.add_vrect(
        x0=start,
        x1=end + pd.Timedelta(days=1),
        fillcolor="#DCEAFE",
        opacity=0.75,
        line_width=0,
        layer="below",
    )
    figure.add_hline(y=cutoff, secondary_y=True, line={"color": AMBER, "dash": "dot"})
    figure.update_yaxes(
        title_text="Activity ratio", tickformat=".0%", rangemode="tozero", secondary_y=False
    )
    limit = max(cutoff, frame["prob"].max(), 0.05)
    figure.update_yaxes(
        title_text="Stress probability",
        tickformat=".0%",
        range=[0, min(limit * 1.2, 1.05)],
        secondary_y=True,
    )
    figure.update_xaxes(hoverformat="%d %b %Y")
    chart(
        style(figure, height=365),
        alt=f"{score_nodes[node_id]} activity and probability around {event_names[event_id]}",
    )

st.subheader("Published event-node results", anchor=False)
ledger = summary.assign(result=summary["detected"].map({1: "Detected", 0: "Missed"}))
columns = {
    "node_name": "Node",
    "result": "Outcome",
    "first_alert": "First in-event alert",
    "first_pre_alert": "First pre-event alert",
    "detection_latency_days": st.column_config.NumberColumn("Latency (days)", format="%d"),
    "lead_days_trough": st.column_config.NumberColumn("Lead to trough (days)", format="%d"),
    "max_prob_in_event": st.column_config.NumberColumn("Peak in event", format="percent"),
}
st.dataframe(
    ledger[list(columns)],
    hide_index=True,
    column_config=columns,
    alt="Published outcomes for the affected event nodes",
)
st.caption(
    "Detection requires an alert during the event window. Lead to trough uses the lowest subsequent "
    "seven-day mean inside the event and is measured after the fact."
)
download_csv(
    summary.reset_index(),
    label="Download event results CSV",
    filename=f"chainsignal_{event_id}.csv",
)
