"""Historical alert triage with episode evidence and CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chainsignal.dashboard.charts import score_history
from chainsignal.dashboard.data import load_dashboard, review_episodes
from chainsignal.dashboard.ui import (
    active_cutoff,
    chart,
    day_label,
    download_csv,
    metric_row,
    node_link,
    pct,
    test_window,
)


def set_reviewed(episode_id: str, reviewed: bool) -> None:
    review = st.session_state.get("reviewed_episodes", set()).copy()
    if reviewed:
        review.add(episode_id)
    else:
        review.discard(episode_id)
    st.session_state.reviewed_episodes = review


data = load_dashboard()
cutoff = active_cutoff(data)
st.title("Alert inbox", anchor=False)
st.caption(f"Held-out test · {test_window(data)} · Review cutoff {pct(cutoff, 4)}")

with st.container(border=True):
    first_row = st.columns([1.35, 1, 1], vertical_alignment="bottom")
    query = first_row[0].text_input(
        "Find a node",
        placeholder="Port or chokepoint name",
        icon=":material/search:",
        key="inbox_search",
        persist_state="session",
    )
    kind = first_row[1].selectbox(
        "Node type",
        ["All nodes", "Ports", "Chokepoints"],
        key="inbox_kind",
        persist_state="session",
    )
    regions = first_row[2].multiselect(
        "Regions",
        sorted(data.test["region"].dropna().unique()),
        placeholder="All regions",
        key="inbox_regions",
        persist_state="session",
    )
    second_row = st.columns([1.35, 1, 1], vertical_alignment="bottom")
    first, last = data.date_bounds
    dates = second_row[0].date_input(
        "Episode start date range",
        value=(first, last),
        min_value=first,
        max_value=last,
        format="YYYY-MM-DD",
        key="inbox_dates",
        persist_state="session",
    )
    review_filter = second_row[1].selectbox(
        "Review status", ["All", "Unreviewed", "Reviewed"], key="inbox_review_filter"
    )
    sort_by = second_row[2].selectbox(
        "Order by", ["Newest start", "Highest score", "Longest span"], key="inbox_sort"
    )

if len(dates) != 2:
    st.info("Select a start and end date to filter episode starts.")
    st.stop()

episodes = review_episodes(data.test, cutoff)
if episodes.empty:
    st.info("Lower the review cutoff to see historical episodes.", title="No alerts at this cutoff")
    st.stop()

reviewed_ids = st.session_state.get("reviewed_episodes", set())
episodes["review_status"] = (
    episodes["episode_id"].isin(reviewed_ids).map({True: "Reviewed", False: "Unreviewed"})
)
episodes["outcome"] = episodes["hit"].map({1: "Label observed", 0: "No label"})
matches = episodes["start"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))
matches &= episodes["node_name"].str.contains(query.strip(), case=False, regex=False, na=False)
if kind != "All nodes":
    matches &= episodes["kind"].eq({"Ports": "port", "Chokepoints": "chokepoint"}[kind])
if regions:
    matches &= episodes["region"].isin(regions)
if review_filter != "All":
    matches &= episodes["review_status"].eq(review_filter)
sort_column = {"Newest start": "start", "Highest score": "max_prob", "Longest span": "days"}[
    sort_by
]
filtered = episodes.loc[matches].sort_values(sort_column, ascending=False, kind="stable")

if filtered.empty:
    st.info("Adjust the date range or filters.", title="No matching episodes")
    st.stop()

metric_row(
    (
        "Matching episodes",
        len(filtered),
        "Alert-days fewer than seven days apart share an episode.",
    ),
    (
        "Unreviewed",
        int(filtered["review_status"].eq("Unreviewed").sum()),
        "Review status in this session.",
    ),
    ("Label observed", int(filtered["hit"].sum()), "Retrospective label in the first seven days."),
    ("Episode precision", pct(filtered["hit"].mean()), "Share of matching episodes with a label."),
)

queue, inspector = st.columns([1.45, 1], gap="medium")
with queue, st.container(border=True):
    st.subheader("Review queue", anchor=False)
    st.dataframe(
        filtered[["start", "node_name", "max_prob", "review_status", "outcome"]],
        hide_index=True,
        height=365,
        column_config={
            "start": st.column_config.DateColumn("Start", format="YYYY-MM-DD"),
            "node_name": "Node",
            "max_prob": st.column_config.NumberColumn("Peak score", format="percent"),
            "review_status": "Review",
            "outcome": "Observed outcome",
        },
        alt="Filtered review queue with episode start, peak score, review status, and observed outcome",
    )
    download_csv(
        filtered.assign(review_cutoff=cutoff),
        label="Download filtered episodes",
        filename="chainsignal_episodes.csv",
    )

with inspector, st.container(border=True):
    st.subheader("Episode details", anchor=False)
    records = filtered.set_index("episode_id")
    labels = {
        key: f"{row.node_name} · {day_label(row.start.date())}" for key, row in records.iterrows()
    }
    selected = st.selectbox(
        "Inspect an episode", list(labels), format_func=labels.__getitem__, key="inbox_episode"
    )
    episode = records.loc[selected]
    start, end = episode["start"], episode["end"]
    duration = f"{episode['days']} calendar day{'s' if episode['days'] != 1 else ''}"
    st.caption(f"{day_label(start.date())} – {day_label(end.date())} · {duration}")
    st.markdown(
        f"**{pct(episode['max_prob'], 2)} peak score** · "
        f"{pct(episode['max_ratio'])} minimum 7-day activity ratio"
    )
    context = data.test.loc[
        data.test["node_id"].eq(episode["node_id"])
        & data.test["date"].between(start - pd.Timedelta(days=7), end + pd.Timedelta(days=7))
    ].sort_values("date")
    figure = score_history(context, cutoff, height=205)
    figure.add_vrect(
        x0=start,
        x1=end + pd.Timedelta(days=1),
        fillcolor="#DCEAFE",
        opacity=0.6,
        line_width=0,
        layer="below",
    )
    chart(figure, alt=f"Score history around the selected {episode['node_name']} episode")

    already_reviewed = episode["review_status"] == "Reviewed"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Reopen review" if already_reviewed else "Mark reviewed",
            icon=":material/restart_alt:" if already_reviewed else ":material/check:",
            on_click=set_reviewed,
            args=(selected, not already_reviewed),
            key="inbox_review",
        )
        node_link(episode["node_name"])
    st.caption("Review marks are saved for the current session.")

st.caption(
    "The observed outcome uses the stress label from the first seven calendar days of each episode."
)
