"""Daily corridor snapshot and historical evidence."""

from __future__ import annotations

import streamlit as st

from chainsignal.dashboard.charts import corridor_map, weekly_chart
from chainsignal.dashboard.data import (
    corridor_snapshot,
    load_dashboard,
    operating_point,
    weekly_rates,
)
from chainsignal.dashboard.ui import (
    EVIDENCE,
    INBOX,
    MAP,
    POLICY,
    REPLAY,
    active_cutoff,
    chart,
    day_label,
    metric_row,
    money,
    node_link,
    pct,
    score_table,
    test_window,
)

data = load_dashboard()
date = st.session_state.score_date
cutoff = active_cutoff(data)
snapshot = corridor_snapshot(data, date, cutoff)
scored = snapshot.dropna(subset=["prob"])
flagged = int(scored["flagged"].sum())

heading, action = st.columns([3, 1], vertical_alignment="center")
with heading:
    st.caption(f"CHINA–EUROPE  /  HISTORICAL SNAPSHOT  /  {day_label(date).upper()}")
    st.title("Corridor overview", anchor=False)
with action:
    st.page_link(INBOX, label="Open alert inbox", icon=":material/arrow_forward:")

peak = scored.iloc[0] if not scored.empty else None
metric_row(
    (
        "Nodes scored",
        f"{len(scored)} / {len(snapshot)}",
        "Configured nodes with a score on this date.",
    ),
    ("Flagged for review", flagged, f"Nodes at or above the {pct(cutoff, 4)} review cutoff."),
    (
        "Peak stress score",
        pct(peak["prob"] if peak is not None else None, 2),
        "Highest score on this date.",
    ),
    (
        "Published test PR-AUC",
        f"{data.champion_metrics['pr_auc']:.3f}",
        "Average precision on the held-out test.",
    ),
)

map_column, ranking = st.columns([2.25, 1], gap="medium")
with map_column, st.container(border=True):
    st.subheader("Corridor status", anchor=False)
    chart(
        corridor_map(snapshot, height=335),
        alt="China–Europe map showing scores at or above the cutoff and unavailable scores",
        key="overview_corridor",
    )
    st.page_link(MAP, label="Explore corridor map", icon=":material/arrow_forward:")
with ranking, st.container(border=True):
    st.subheader("Highest scores", anchor=False)
    if scored.empty:
        st.info("Scores are unavailable for this date.")
    else:
        score_table(scored.head(7), show_status=False)
        st.caption(f"{flagged} of {len(scored)} scored nodes are at or above {pct(cutoff, 4)}.")
        node_link(peak["node_name"], label="Inspect highest-scored node")

trend, evidence = st.columns([2.25, 1], gap="medium")
with trend, st.container(border=True):
    st.subheader("Weekly alert and stress rates", anchor=False)
    st.caption(f"Held-out test · {test_window(data)} · cutoff {pct(cutoff, 4)}")
    chart(
        weekly_chart(weekly_rates(data.test, cutoff)),
        alt="Weekly alert rate at the active cutoff and observed stress-label rate",
    )
with evidence, st.container(border=True):
    st.subheader("Test and replay results", anchor=False)
    point = operating_point(data.test, cutoff)
    st.markdown(
        f"**{point.episodes:,} review episodes**  \n"
        f"{pct(point.precision)} alert-day precision · {pct(point.recall)} recall"
    )
    st.markdown(
        f"**{data.economics['events_detected']} of {data.economics['events_total']} replays detected**  \n"
        f"{pct(data.champion_metrics['prevalence'], 2)} held-out stress-label rate"
    )
    published_net = (
        data.economics["event_protected_value_usd"] - data.economics["test_review_cost_usd"]
    )
    st.caption(f"Published illustrative program net {money(published_net)}.")
    st.page_link(REPLAY, label="Review historical events", icon=":material/history:")
    st.page_link(POLICY, label="Evaluate review costs", icon=":material/tune:")
    st.page_link(EVIDENCE, label="Inspect model evidence", icon=":material/analytics:")

labels = data.config["labels"]
st.caption(
    f"Stress target • A node’s next {labels['horizon_days']}-day mean container activity at least "
    f"{labels['drop_threshold']:.0%} below its trailing {labels['lookback_days']}-day median. "
    "Use the score as a review signal alongside operational evidence."
)
