"""ChainSignal Streamlit cockpit.

Run from the project root:
    $env:PYTHONPATH='src'
    python -m streamlit run src/chainsignal/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from chainsignal.config import load_config
from chainsignal.config import nodes as config_nodes
from chainsignal.eval.economics import episode_frame as episode_table

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

TEAL = "#0F766E"
TEAL_LIGHT = "#5EEAD4"
TEAL_PALE = "#F0FDFA"
INK = "#0F172A"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
AMBER = "#D97706"
ROSE = "#BE123C"
GRID = "#E2E8F0"

st.set_page_config(
    page_title="ChainSignal · Corridor Early-Warning Cockpit",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.3rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: #F0FDFA;
        border: 1px solid #CCFBF1;
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] {color: #64748B; font-size: 0.82rem;}
    div[data-testid="stMetricValue"] {color: #0F766E; font-size: 1.55rem;}
    div[data-testid="stMetricValue"] > div {white-space: nowrap;}
    .cs-note {
        background: #F0FDFA;
        border-left: 4px solid #0F766E;
        padding: 10px 14px;
        border-radius: 4px;
        color: #134E4A;
        font-size: 0.92rem;
    }
    .cs-warn {
        background: #FFF7ED;
        border-left: 4px solid #D97706;
        padding: 10px 14px;
        border-radius: 4px;
        color: #7C2D12;
        font-size: 0.92rem;
    }
    .cs-kicker {
        color: #0F766E;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.1rem;
    }
    .cs-title {
        color: #0F172A;
        font-size: 2.1rem;
        font-weight: 700;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }
    .cs-sub {
        color: #64748B;
        font-size: 1.0rem;
        margin-bottom: 1.0rem;
    }
    .cs-section {
        color: #0F766E;
        font-size: 1.05rem;
        font-weight: 700;
        margin-top: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .cs-small {color: #64748B; font-size: 0.82rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts(root: str) -> dict[str, object]:
    reports = Path(root) / "reports"
    processed = Path(root) / "data" / "processed"
    required = [
        "test_predictions.parquet",
        "policy_predictions.parquet",
        "event_predictions.parquet",
        "event_backtest.csv",
        "event_value.csv",
        "threshold_frontier.csv",
        "model_metrics.csv",
        "feature_importance.csv",
        "pr_curve.csv",
        "run_metadata.json",
        "economics.json",
    ]
    missing = [name for name in required if not (reports / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing artifacts: " + ", ".join(missing) + ". Run the pipeline first."
        )
    return {
        "test": pd.read_parquet(reports / "test_predictions.parquet"),
        "policy": pd.read_parquet(reports / "policy_predictions.parquet"),
        "events": pd.read_parquet(reports / "event_predictions.parquet"),
        "event_summary": pd.read_csv(reports / "event_backtest.csv"),
        "event_value": pd.read_csv(reports / "event_value.csv"),
        "frontier": pd.read_csv(reports / "threshold_frontier.csv"),
        "metrics": pd.read_csv(reports / "model_metrics.csv"),
        "importance": pd.read_csv(reports / "feature_importance.csv"),
        "pr_curve": pd.read_csv(reports / "pr_curve.csv"),
        "graph": pd.read_csv(processed / "graph_metrics.csv"),
        "metadata": json.loads((reports / "run_metadata.json").read_text(encoding="utf-8")),
        "economics": json.loads((reports / "economics.json").read_text(encoding="utf-8")),
    }


def money(value: float) -> str:
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.2f}M"
    if abs(value) >= 1e3:
        return f"${value / 1e3:,.0f}K"
    return f"${value:,.0f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}%}"


def style_figure(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 42, "b": 10},
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": INK, "size": 12},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        title={"x": 0, "xanchor": "left"},
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def metric_row(items: list[tuple[str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items, strict=False):
        column.metric(label, value)


def compute_operating_point(test: pd.DataFrame, threshold: float) -> dict[str, float]:
    alerts = test[test["prob"] >= threshold]
    positives = test["label"].astype(int)
    tp = int(alerts["label"].sum())
    precision = tp / len(alerts) if len(alerts) else 0.0
    recall = tp / int(positives.sum()) if positives.sum() else 0.0
    episodes = episode_table(test, threshold)
    return {
        "threshold": threshold,
        "alerts": len(alerts),
        "alert_rate": len(alerts) / len(test) if len(test) else 0.0,
        "precision": precision,
        "recall": recall,
        "episodes": len(episodes),
        "episode_precision": float(episodes["hit"].mean()) if len(episodes) else 0.0,
    }


def page_overview(
    artifacts: dict[str, object], threshold: float, node_lookup: dict[str, object]
) -> None:
    test = artifacts["test"]
    event_summary = artifacts["event_summary"]
    economics = artifacts["economics"]
    metadata = artifacts["metadata"]
    test_row = artifacts["metrics"][
        (artifacts["metrics"]["split"] == "test")
        & (artifacts["metrics"]["model"] == metadata["champion"])
    ].iloc[0]
    op = compute_operating_point(test, threshold)

    st.markdown('<div class="cs-kicker">Command center</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cs-title">Corridor early warning, without the black box.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="cs-sub">A calibrated stress score for every port and chokepoint on a '
        "stylised China-EU container corridor. Public physical-activity data; explicit economics; "
        "no fabricated savings.</div>",
        unsafe_allow_html=True,
    )
    metric_row(
        [
            ("PR-AUC", f"{test_row['pr_auc']:.3f}"),
            ("ROC-AUC", f"{test_row['roc_auc']:.3f}"),
            ("Recall", pct(op["recall"])),
            ("Precision", pct(op["precision"])),
            ("Episodes", f"{op['episodes']:,}"),
        ]
    )
    st.caption(
        f"Operating cutoff {threshold:.3f} | {op['alerts']:,} alert-days across "
        f"{len(test):,} out-of-time node-days | base rate {test_row['prevalence']:.1%} | "
        f"model {metadata['champion']}."
    )

    left, right = st.columns([1.55, 1.0], gap="large")
    with left:
        st.markdown(
            '<div class="cs-section">Alert volume vs realised stress</div>', unsafe_allow_html=True
        )
        frame = test.copy()
        frame["week"] = frame["date"].dt.to_period("W").dt.start_time
        weekly = frame.groupby("week").agg(
            alert_rate=("alert", "mean"), stress_rate=("label", "mean")
        )
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=weekly.index,
                y=weekly["alert_rate"] * 100,
                name="Alert rate",
                line={"color": TEAL, "width": 2.2},
                fill="tozeroy",
                fillcolor="rgba(15,118,110,0.10)",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=weekly.index,
                y=weekly["stress_rate"] * 100,
                name="Observed stress rate",
                line={"color": ROSE, "width": 2.0},
            )
        )
        figure.update_layout(yaxis_title="Share of node-days (%)")
        st.plotly_chart(style_figure(figure, 350), width="stretch")
        st.markdown(
            '<div class="cs-note">The score is not a forecast of TEU. It is a ranked, calibrated '
            "signal that a node is entering a sustained activity drop, early enough to review "
            "rerouting or expediting.</div>",
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="cs-section">Latest stress ranking</div>', unsafe_allow_html=True)
        latest_date = test["date"].max()
        latest = test[test["date"] == latest_date].sort_values("prob", ascending=False).head(8)
        display = latest[["node_name", "prob"]].copy()
        display.columns = ["Node", "Prob."]
        display["Prob."] = display["Prob."].map(lambda value: f"{value:.1%}")
        st.dataframe(display, hide_index=True, width="stretch", height=310)
        st.caption(f"Scores on {latest_date.date()}. Full history in the alert inbox.")

    st.markdown('<div class="cs-section">Historical replay</div>', unsafe_allow_html=True)
    nodes = event_summary[event_summary["kind"] != "corridor"]
    cards = st.columns(3)
    for column, (_, event) in zip(cards, artifacts["event_value"].iterrows(), strict=False):
        event_nodes = nodes[nodes["event_id"] == event["event_id"]]
        lead = event_nodes["lead_days_trough"].max()
        detected = bool(event["detected"])
        latency_text = f"{int(event['detection_latency_days'])} d" if detected else "-"
        lead_text = f"{int(lead)} d" if pd.notna(lead) else "-"
        column.markdown(
            f"**{event['event_name']}**  \n"
            f"Detected: **{'yes' if detected else 'no'}**  \n"
            f"First alert latency: **{latency_text}**  \n"
            f"Lead to trough: **{lead_text}**  \n"
            f"Protected value: **{money(event['protected_value_usd'])}**"
        )
    st.caption(
        f"Event-window net {money(economics['event_net_value_usd'])}; program net at "
        f"{economics['test_threshold']:.4f} is "
        f"{money(economics['event_protected_value_usd'] - economics['test_review_cost_usd'])} "
        "after all review episodes. See Model & value for the break-even and limitations."
    )


def page_inbox(
    artifacts: dict[str, object], threshold: float, node_lookup: dict[str, object]
) -> None:
    test = artifacts["test"]
    st.markdown('<div class="cs-kicker">Alert inbox</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cs-title">One row per reviewable episode.</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="cs-sub">Consecutive alert-days collapse into a single review task. '
        "The outcome column is retrospective and is shown for evaluation, not at decision time.</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.0, 1.0])
    with left:
        kinds = st.multiselect("Node type", ["port", "chokepoint"], default=["port", "chokepoint"])
    with right:
        regions = st.multiselect(
            "Region",
            sorted(test["region"].dropna().unique().tolist()),
            default=sorted(test["region"].dropna().unique().tolist()),
        )
    episodes = episode_table(test, threshold)
    if episodes.empty:
        st.info("No episodes at this cutoff. Lower the threshold in the sidebar.")
        return
    filtered = episodes[episodes["kind"].isin(kinds) & episodes["region"].isin(regions)].copy()
    filtered["start"] = filtered["start"].dt.date
    filtered["end"] = filtered["end"].dt.date
    filtered["Outcome"] = np.where(filtered["hit"] == 1, "Stress confirmed", "No stress")
    display = filtered[
        [
            "start",
            "end",
            "days",
            "node_name",
            "kind",
            "region",
            "max_prob",
            "max_ratio",
            "active_events",
            "Outcome",
        ]
    ].copy()
    display.columns = [
        "Start",
        "End",
        "Days",
        "Node",
        "Type",
        "Region",
        "Max prob",
        "Min 7d ratio",
        "Active events",
        "Outcome",
    ]
    display["Max prob"] = display["Max prob"].map(lambda value: f"{value:.1%}")
    display["Min 7d ratio"] = display["Min 7d ratio"].map(lambda value: f"{value:.2f}")

    metric_row(
        [
            ("Episodes", f"{len(filtered):,}"),
            ("Confirmed", f"{int(filtered['hit'].sum()):,}"),
            ("Ep. precision", pct(filtered["hit"].mean())),
            ("Median days", f"{filtered['days'].median():.0f}"),
        ]
    )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        height=430,
        column_config={
            "Max prob": st.column_config.TextColumn(
                help="Highest calibrated probability in the episode"
            ),
            "Outcome": st.column_config.TextColumn(
                help="Retrospective: any positive label in the first 7 days"
            ),
        },
    )
    st.download_button(
        "Download episodes as CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="chainsignal_episodes.csv",
        mime="text/csv",
    )
    st.markdown(
        '<div class="cs-warn">An episode is not a confirmed disruption. At the selected cutoff, '
        f"{pct(filtered['hit'].mean())} of episodes contain a labelled stress day; the rest are "
        "review cost. The economics page prices that trade-off.</div>",
        unsafe_allow_html=True,
    )


def page_map(artifacts: dict[str, object], node_lookup: dict[str, object]) -> None:
    test = artifacts["test"]
    config = load_config()
    nodes = config_nodes(config)
    st.markdown('<div class="cs-kicker">Corridor map</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cs-title">Where the corridor is stressed.</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="cs-sub">Node colour is the calibrated probability on the selected date. '
        "The dashed line is a schematic sequence, not a routing engine.</div>",
        unsafe_allow_html=True,
    )

    dates = sorted(test["date"].dt.date.unique())
    selected = st.select_slider(
        "Score date",
        options=dates,
        value=dates[-1],
        format_func=lambda value: value.strftime("%d %b %Y"),
    )
    day = test[test["date"].dt.date == selected].set_index("node_id")
    if day.empty:
        st.info("No scores for this date.")
        return

    route = ["port1188", "chokepoint5", "chokepoint4", "chokepoint1", "chokepoint8", "port1114"]
    route_nodes = [node_lookup[item] for item in route if item in node_lookup]
    figure = go.Figure()
    figure.add_trace(
        go.Scattergeo(
            lon=[node.lon for node in route_nodes],
            lat=[node.lat for node in route_nodes],
            mode="lines",
            line={"width": 1.6, "color": SLATE, "dash": "dot"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for kind, marker, size, label in (
        ("port", "circle", 11, "Port"),
        ("chokepoint", "diamond", 10, "Chokepoint"),
    ):
        subset = [node for node in nodes if node.kind == kind]
        values = [
            float(day.loc[node.id, "prob"]) if node.id in day.index else 0.0 for node in subset
        ]
        figure.add_trace(
            go.Scattergeo(
                lon=[node.lon for node in subset],
                lat=[node.lat for node in subset],
                text=[node.name for node in subset],
                customdata=[
                    [
                        node.region,
                        f"{float(day.loc[node.id, 'ratio_7']):.2f}"
                        if node.id in day.index
                        else "-",
                        f"{float(day.loc[node.id, 'prob']):.1%}" if node.id in day.index else "-",
                    ]
                    for node in subset
                ],
                hovertemplate=(
                    "<b>%{text}</b><br>%{customdata[0]}<br>"
                    "7d ratio %{customdata[1]}<br>probability %{customdata[2]}<extra></extra>"
                ),
                mode="markers",
                marker={
                    "size": size,
                    "symbol": marker,
                    "color": values,
                    "colorscale": "RdYlGn_r",
                    "cmin": 0,
                    "cmax": 0.8,
                    "line": {"width": 1.2, "color": "white"},
                    "colorbar": {
                        "title": "Stress<br>probability",
                        "thickness": 12,
                        "len": 0.7,
                    },
                },
                name=label,
            )
        )
    figure.update_geos(
        scope="world",
        projection_type="natural earth",
        showcountries=True,
        countrycolor="white",
        showland=True,
        landcolor="#F1F5F9",
        showocean=True,
        oceancolor="#EFF6FF",
        fitbounds="locations",
        showframe=False,
    )
    figure.update_layout(
        height=560,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0},
    )
    st.plotly_chart(figure, width="stretch")

    left, right = st.columns([1.2, 1.0], gap="large")
    with left:
        st.markdown('<div class="cs-section">Top nodes on this date</div>', unsafe_allow_html=True)
        ranking = (
            day.reset_index()
            .sort_values("prob", ascending=False)
            .head(10)[["node_name", "kind", "prob"]]
            .copy()
        )
        ranking["prob"] = ranking["prob"].map(lambda value: f"{value:.1%}")
        ranking.columns = ["Node", "Type", "Prob."]
        st.dataframe(ranking, hide_index=True, width="stretch")
    with right:
        st.markdown('<div class="cs-section">How to read the map</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="cs-note">Red nodes are under stress today; green nodes are near their '
            "28-day norm. The graph layer lets a chokepoint shock raise the score of every "
            "dependent port before the port's own calls fall.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="cs-warn">PortWatch measures vessel calls and transits, not TEU. The map '
            "shows physical activity, not booked volume or revenue.</div>",
            unsafe_allow_html=True,
        )


def page_replay(artifacts: dict[str, object]) -> None:
    events = artifacts["events"]
    summary = artifacts["event_summary"]
    st.markdown('<div class="cs-kicker">Event replay</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cs-title">What the model saw before the trough.</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="cs-sub">Each replay model is refit with data ending 30 days before the event. '
        "The alert is real-time; the trough is retrospective.</div>",
        unsafe_allow_html=True,
    )

    event_ids = sorted(events["event_id"].unique().tolist())
    selected = st.selectbox("Event", event_ids)
    event_frame = events[events["event_id"] == selected].copy()
    node_ids = sorted(event_frame["node_id"].unique().tolist())
    primary = {
        "suez-2021": "chokepoint1",
        "shanghai-2022": "port1188",
        "red-sea-2023": "chokepoint4",
    }.get(selected, node_ids[0])
    node_id = st.selectbox(
        "Node",
        node_ids,
        index=node_ids.index(primary) if primary in node_ids else 0,
    )
    frame = event_frame[event_frame["node_id"] == node_id].sort_values("date")
    event_meta = summary[(summary["event_id"] == selected) & (summary["node_id"] == node_id)]
    if event_meta.empty:
        event_meta = summary[(summary["event_id"] == selected) & (summary["kind"] == "corridor")]
    meta = event_meta.iloc[0]
    start = pd.Timestamp(meta["event_start"])
    end = pd.Timestamp(meta["event_end"])

    metric_row(
        [
            ("Detected", "Yes" if meta["detected"] else "No"),
            ("First alert", str(meta["first_alert"]) if pd.notna(meta["first_alert"]) else "-"),
            (
                "Latency (d)",
                f"{int(meta['detection_latency_days'])}"
                if pd.notna(meta["detection_latency_days"])
                else "-",
            ),
            (
                "Lead (days)",
                f"{int(meta['lead_days_trough'])}" if pd.notna(meta["lead_days_trough"]) else "-",
            ),
            ("Max prob", f"{meta['max_prob_in_event']:.1%}"),
        ]
    )

    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["ratio_7"],
            name="7-day activity / 28-day median",
            line={"color": SLATE, "width": 2.0},
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=frame["date"],
            y=frame["prob"],
            name="Stress probability",
            line={"color": TEAL, "width": 2.4},
        ),
        secondary_y=True,
    )
    alerts = frame[frame["alert"] == 1]
    figure.add_trace(
        go.Scatter(
            x=alerts["date"],
            y=alerts["prob"],
            name="Alert",
            mode="markers",
            marker={"color": ROSE, "size": 7},
        ),
        secondary_y=True,
    )
    figure.add_vrect(
        x0=start,
        x1=end,
        fillcolor=TEAL,
        opacity=0.08,
        line_width=0,
        annotation_text="event window",
        annotation_position="top left",
    )
    figure.update_yaxes(title_text="Activity ratio", secondary_y=False, range=[0, 1.45])
    figure.update_yaxes(title_text="Probability", secondary_y=True, range=[0, 1.02])
    figure.update_layout(
        height=440,
        margin={"l": 10, "r": 10, "t": 42, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        paper_bgcolor="white",
        plot_bgcolor="white",
        title={"text": f"{meta['event_name']} | {meta['node_name']}", "x": 0},
    )
    figure.update_xaxes(gridcolor=GRID)
    st.plotly_chart(figure, width="stretch")

    left, right = st.columns([1.0, 1.0], gap="large")
    with left:
        st.markdown('<div class="cs-section">Replay ledger</div>', unsafe_allow_html=True)
        ledger = summary[summary["event_id"] == selected][
            [
                "node_name",
                "detected",
                "first_alert",
                "detection_latency_days",
                "lead_days_trough",
                "max_prob_in_event",
            ]
        ].copy()
        ledger.columns = [
            "Node",
            "Detected",
            "First alert",
            "Latency (d)",
            "Lead to trough (d)",
            "Max prob",
        ]
        ledger["Max prob"] = ledger["Max prob"].map(
            lambda value: f"{value:.0%}" if pd.notna(value) else "-"
        )
        st.dataframe(ledger, hide_index=True, width="stretch")
    with right:
        st.markdown(
            '<div class="cs-section">What this replay does not say</div>', unsafe_allow_html=True
        )
        st.markdown(
            '<div class="cs-warn">The replay catches Shanghai 2022: Ningbo alerts one day after '
            "onset and 60 days before its trough, and Shanghai alerts four days after onset and 28 "
            "days before its trough. It misses Suez 2021 and the Red Sea diversion because their "
            "scores peak below the event-specific cutoffs. At a common 0.11 cutoff the Red Sea would "
            "alert three days after onset and 21 days before its trough, but Suez would still be "
            "missed. The replay is a stress test, not a promise of pre-event prediction.</div>",
            unsafe_allow_html=True,
        )


def page_model(artifacts: dict[str, object], threshold: float) -> None:
    test = artifacts["test"]
    metrics = artifacts["metrics"]
    metadata = artifacts["metadata"]
    frontier = artifacts["frontier"]
    economics = artifacts["economics"]
    test_row = metrics[
        (metrics["split"] == "test") & (metrics["model"] == metadata["champion"])
    ].iloc[0]

    st.markdown('<div class="cs-kicker">Model & value</div>', unsafe_allow_html=True)
    st.markdown('<div class="cs-title">Evidence, not a leaderboard.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cs-sub">Ranking, calibration, ablations, and the review-cost frontier. '
        "The test set is never used for model or cutoff selection.</div>",
        unsafe_allow_html=True,
    )
    metric_row(
        [
            ("PR-AUC", f"{test_row['pr_auc']:.3f}"),
            ("ROC-AUC", f"{test_row['roc_auc']:.3f}"),
            ("Brier", f"{test_row['brier']:.4f}"),
            ("ECE", f"{test_row['ece']:.4f}"),
            ("Base rate", pct(test_row["prevalence"])),
        ]
    )

    left, right = st.columns([1.05, 1.0], gap="large")
    with left:
        st.markdown('<div class="cs-section">Precision-recall</div>', unsafe_allow_html=True)
        curve = artifacts["pr_curve"]
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=curve["recall"],
                y=curve["precision"],
                name="Model",
                line={"color": TEAL, "width": 2.6},
            )
        )
        figure.add_hline(
            y=test_row["prevalence"],
            line={"color": AMBER, "dash": "dash"},
            annotation_text="base rate",
            annotation_position="bottom right",
        )
        figure.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1])
        st.plotly_chart(style_figure(figure, 330), width="stretch")
    with right:
        st.markdown('<div class="cs-section">Calibration</div>', unsafe_allow_html=True)
        frame = test.copy()
        frame["bucket"] = pd.qcut(frame["prob"], q=10, duplicates="drop")
        table = frame.groupby("bucket", observed=True).agg(
            predicted=("prob", "mean"), observed=("label", "mean")
        )
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=table["predicted"],
                y=table["observed"],
                mode="lines+markers",
                name="Deciles",
                line={"color": TEAL, "width": 2.2},
            )
        )
        limit = max(0.35, float(table["predicted"].max()) * 1.1)
        figure.add_trace(
            go.Scatter(
                x=[0, limit],
                y=[0, limit],
                mode="lines",
                name="Perfect",
                line={"color": SLATE_LIGHT, "dash": "dash"},
            )
        )
        figure.update_layout(
            xaxis_title="Mean predicted probability",
            yaxis_title="Observed stress rate",
            xaxis_range=[0, limit],
            yaxis_range=[0, limit],
        )
        st.plotly_chart(style_figure(figure, 330), width="stretch")

    st.markdown('<div class="cs-section">Ablations</div>', unsafe_allow_html=True)
    ablation = metrics[
        (metrics["split"] == "test")
        & (metrics["model"].str.startswith("Ablation") | (metrics["model"] == metadata["champion"]))
    ].copy()
    ablation["Variant"] = ablation["model"].str.replace("Ablation: ", "", regex=False)
    ablation.loc[ablation["model"] == metadata["champion"], "Variant"] = "Full model"
    display = ablation[
        ["Variant", "pr_auc", "roc_auc", "brier", "ece", "precision", "recall"]
    ].copy()
    display.columns = ["Variant", "PR-AUC", "ROC-AUC", "Brier", "ECE", "Precision", "Recall"]
    for column in ["PR-AUC", "ROC-AUC"]:
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    for column in ["Brier", "ECE"]:
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    for column in ["Precision", "Recall"]:
        display[column] = display[column].map(lambda value: f"{value:.1%}")
    st.dataframe(display, hide_index=True, width="stretch")
    st.caption(
        "Graph context adds about 1.6 PR points over core activity features. Attention is neutral "
        "on the test set and is kept as an explainable context layer, not as the edge."
    )

    left, right = st.columns([1.0, 1.0], gap="large")
    with left:
        st.markdown('<div class="cs-section">Threshold frontier</div>', unsafe_allow_html=True)
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=frontier["threshold"],
                y=frontier["precision"] * 100,
                name="Precision",
                line={"color": TEAL, "width": 2.2},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=frontier["threshold"],
                y=frontier["recall"] * 100,
                name="Recall",
                line={"color": AMBER, "width": 2.2},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=frontier["threshold"],
                y=frontier["episode_precision"] * 100,
                name="Episode precision",
                line={"color": SLATE, "width": 1.8, "dash": "dash"},
            )
        )
        figure.add_vline(x=threshold, line={"color": ROSE, "dash": "dot"})
        figure.update_layout(
            xaxis_title="Threshold",
            yaxis_title="Percent",
            yaxis_range=[0, 102],
        )
        st.plotly_chart(style_figure(figure, 330), width="stretch")
    with right:
        st.markdown('<div class="cs-section">Review economics</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="cs-note">
            <b>Assumptions.</b> Annual freight exposure {money(economics["assumptions"]["annual_freight_exposure_usd"])} |
            reroutable {pct(economics["assumptions"]["reroutable_share"])} |
            loss rate {pct(economics["assumptions"]["loss_rate"])} |
            review cost {money(economics["assumptions"]["alert_review_cost_usd"])} per episode |
            minimum lead {economics["assumptions"]["min_lead_days"]} days |
            maximum protected {economics["assumptions"]["max_protected_days"]} days.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="cs-warn">
            <b>Result.</b> The event replay detects one of three events: Shanghai 2022 protects
            {money(economics["event_protected_value_usd"])} for {money(economics["event_review_cost_usd"])}
            of review, a net of {money(economics["event_net_value_usd"])}. Charging all test review at
            {economics["test_threshold"]:.4f} ({money(economics["test_review_cost_usd"])}) against
            that one event gives a program net of
            {money(economics["event_protected_value_usd"] - economics["test_review_cost_usd"])}.
            These are illustrative, not audited savings.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "The model is not a causal estimate. It does not include TEU, bookings, carrier "
            "schedules, inventory, or a live pilot."
        )

    st.markdown(
        '<div class="cs-section">Top positive permutation importances</div>', unsafe_allow_html=True
    )
    importance = artifacts["importance"]
    positive = importance[importance["importance_mean"] > 0].head(12).iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=positive["importance_mean"],
            y=positive["feature"],
            orientation="h",
            marker_color=TEAL,
        )
    )
    figure.update_layout(xaxis_title="Drop in average precision when permuted")
    st.plotly_chart(style_figure(figure, 380), width="stretch")
    st.caption(
        "Correlated features can show negative permutation importance; only positive contributors "
        "are plotted. The dominant feature is the current 7-day activity ratio, which is why the "
        "model is best read as a persistence detector with graph context."
    )


def main() -> None:
    artifacts = load_artifacts(str(ROOT))
    config = load_config()
    node_lookup = {node.id: node for node in config_nodes(config)}

    with st.sidebar:
        st.markdown("### ChainSignal")
        st.caption("China-EU container corridor early warning")
        page = st.radio(
            "View",
            ["Overview", "Alert inbox", "Corridor map", "Event replay", "Model & value"],
            label_visibility="collapsed",
        )
        st.divider()
        threshold = st.slider(
            "Review cutoff",
            min_value=0.05,
            max_value=0.90,
            value=float(artifacts["metadata"]["threshold"]),
            step=0.0001,
            format="%.4f",
            help="Consecutive alert-days above this probability collapse into one review episode.",
        )
        st.caption(
            f"View cutoff: **{threshold:.4f}**. The trained model's selected policy cutoff is "
            f"**{artifacts['metadata']['threshold']:.4f}**."
        )
        st.divider()
        st.markdown(
            '<div class="cs-small"><b>Data</b><br>PortWatch daily port calls and chokepoint '
            "transits; Wikimedia pageviews; PortWatch hazard events.<br><br>"
            "<b>Scope</b><br>21 ports and 10 chokepoints, 2019-01-01 to 2026-11-30. "
            "Out-of-time test starts 2024-01-01.<br><br>"
            "<b>Rule</b><br>No fabricated metrics. Every number is reproducible from "
            "<code>reports/</code>.</div>",
            unsafe_allow_html=True,
        )

    if page == "Overview":
        page_overview(artifacts, threshold, node_lookup)
    elif page == "Alert inbox":
        page_inbox(artifacts, threshold, node_lookup)
    elif page == "Corridor map":
        page_map(artifacts, node_lookup)
    elif page == "Event replay":
        page_replay(artifacts)
    else:
        page_model(artifacts, threshold)


if __name__ == "__main__":
    main()
