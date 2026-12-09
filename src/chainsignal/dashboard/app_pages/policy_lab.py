"""Historical review-cost and cutoff scenarios."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chainsignal.dashboard.charts import style
from chainsignal.dashboard.data import load_dashboard, operating_point
from chainsignal.dashboard.ui import (
    AMBER,
    BLUE,
    TEAL,
    active_cutoff,
    chart,
    download_csv,
    metric_row,
    money,
    pct,
    test_window,
)

data = load_dashboard()
cutoff = active_cutoff(data)
assumptions = data.economics["assumptions"]
published_cost = int(assumptions["alert_review_cost_usd"])
baseline = operating_point(data.test, data.cutoff)
scenario = baseline if cutoff == data.cutoff else operating_point(data.test, cutoff)

st.title("Policy lab", anchor=False)
st.caption(f"Held-out test · {test_window(data)} · Adjust the scenario cutoff in the sidebar.")

cost_col, budget_col = st.columns(2)
unit_cost = cost_col.number_input(
    "Review cost per episode (USD)",
    min_value=0,
    value=published_cost,
    step=100,
    key="scenario_review_cost",
    persist_state="session",
    required=True,
)
budget = budget_col.number_input(
    "Budget for the test window (USD)",
    min_value=0,
    value=1_000_000,
    step=25_000,
    key="scenario_budget",
    persist_state="session",
    required=True,
)
review_cost = scenario.episodes * unit_cost
balance = budget - review_cost
budget_label = "Budget headroom" if balance >= 0 else "Over budget"
metric_row(
    ("Scenario cutoff", pct(cutoff, 4), "Scores at or above this probability enter review."),
    ("Review episodes", f"{scenario.episodes:,}", "Deduplicated episodes at the current cutoff."),
    ("Total review cost", money(review_cost), "Episode count multiplied by your cost per review."),
    (
        budget_label,
        money(abs(balance)),
        "Difference between the scenario cost and your test-window budget.",
    ),
)

volume, quality = st.columns(2, gap="medium")
with volume, st.container(border=True):
    st.subheader("Review workload by cutoff", anchor=False)
    frontier = data.frontier.sort_values("threshold")
    load = go.Figure(
        go.Scatter(
            x=frontier["threshold"],
            y=frontier["episodes"],
            name="Sampled cutoffs",
            mode="markers",
            marker={"color": BLUE, "size": 7, "opacity": 0.85},
            hovertemplate="Cutoff %{x:.2%}<br>%{y:,} episodes<extra></extra>",
        )
    )
    load.add_scatter(
        x=[cutoff],
        y=[scenario.episodes],
        mode="markers",
        name="Scenario",
        marker={"color": AMBER, "size": 12, "symbol": "diamond"},
        hovertemplate="Cutoff %{x:.2%}<br>%{y:,} episodes<extra>Scenario</extra>",
    )
    load.add_vline(x=data.cutoff, line={"color": TEAL, "dash": "dot"})
    load.update_xaxes(title="Review cutoff", tickformat=".0%", range=[0, 1.02])
    load.update_yaxes(title="Episodes", rangemode="tozero")
    chart(
        style(load, height=285),
        alt="Historical review episodes at sampled cutoffs and the active scenario",
    )
    st.caption("The vertical line marks the published cutoff.")

with quality, st.container(border=True):
    st.subheader("Published policy and scenario", anchor=False)
    policy_rows = pd.DataFrame(
        [
            {
                **asdict(point),
                "policy": label,
                "review_cost_per_episode_usd": per_review,
                "review_cost_usd": per_review * point.episodes,
            }
            for label, point, per_review in (
                ("Published", baseline, published_cost),
                ("Scenario", scenario, unit_cost),
            )
        ]
    )
    published, active = policy_rows.iloc[0], policy_rows.iloc[1]
    comparison = pd.DataFrame(
        [
            ("Cutoff", pct(published["threshold"], 4), pct(active["threshold"], 4)),
            ("Alert-days", f"{published['alert_days']:,}", f"{active['alert_days']:,}"),
            ("Review episodes", f"{published['episodes']:,}", f"{active['episodes']:,}"),
            ("Alert-day precision", pct(published["precision"]), pct(active["precision"])),
            ("Alert-day recall", pct(published["recall"]), pct(active["recall"])),
            (
                "Episode precision",
                pct(published["episode_precision"]),
                pct(active["episode_precision"]),
            ),
            ("Review cost", money(published["review_cost_usd"]), money(active["review_cost_usd"])),
        ],
        columns=["Metric", "Published", "Scenario"],
    )
    st.dataframe(
        comparison,
        hide_index=True,
        height=281,
        alt="Published policy and active scenario comparison",
    )

download_csv(
    policy_rows.assign(budget_usd=[None, budget], budget_balance_usd=[None, balance]),
    label="Download policy comparison CSV",
    filename="chainsignal_policy_comparison.csv",
)

with st.container(border=True):
    st.subheader("Published replay economics", anchor=False)
    protected = data.economics["event_protected_value_usd"]
    published_review = data.economics["test_review_cost_usd"]
    break_even = money(protected / baseline.episodes) if baseline.episodes else "—"
    metric_row(
        (
            "Illustrative protected value",
            money(protected),
            "Protected value from the published event replays.",
        ),
        (
            "Published program net",
            money(protected - published_review),
            "Replay protected value less published test review cost.",
        ),
        (
            "Break-even cost per review",
            break_even,
            "Published replay protected value divided by published test episodes.",
        ),
    )
    st.caption(
        f"Published assumptions • {money(assumptions['annual_freight_exposure_usd'])} annual freight "
        f"exposure · {pct(assumptions['reroutable_share'], 0)} reroutable · "
        f"{pct(assumptions['loss_rate'], 0)} loss rate · {assumptions['min_lead_days']}-day minimum lead · "
        f"{assumptions['max_protected_days']}-day protection cap. Scenario controls reprice test "
        "review. Published event detections use event-specific cutoffs."
    )
