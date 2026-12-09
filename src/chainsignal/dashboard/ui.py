"""Shared dashboard presentation and navigation."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chainsignal.dashboard.data import DashboardData

OVERVIEW = "dashboard/app_pages/overview.py"
INBOX = "dashboard/app_pages/alert_inbox.py"
MAP = "dashboard/app_pages/corridor_map.py"
PROFILE = "dashboard/app_pages/node_profile.py"
REPLAY = "dashboard/app_pages/event_replay.py"
POLICY = "dashboard/app_pages/policy_lab.py"
EVIDENCE = "dashboard/app_pages/model_evidence.py"

INK = "#142843"
MUTED = "#556982"
GRID = "#DCE6F0"
BLUE = "#175FC4"
TEAL = "#007C80"
AMBER = "#A95809"
UNAVAILABLE = "#718096"


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}%}"


def money(value: float) -> str:
    return f"{'−' if value < 0 else ''}${abs(value):,.0f}"


def day_label(value: date) -> str:
    return value.strftime("%d %b %Y").lstrip("0")


def test_window(data: DashboardData) -> str:
    start, end = data.date_bounds
    return f"{day_label(start)} – {day_label(end)}"


def active_cutoff(data: DashboardData) -> float:
    percent = st.session_state.cutoff_pct
    return data.cutoff if percent == data.cutoff * 100 else percent / 100


def metric_row(*items: tuple[str, str | int, str]) -> None:
    with st.container(horizontal=True):
        for label, value, help_text in items:
            st.metric(label, value, help=help_text, border=True)


def chart(figure: go.Figure, *, alt: str, key: str | None = None, map_view: bool = False) -> None:
    st.plotly_chart(
        figure,
        theme=None,
        key=key,
        alt=alt,
        config={"displayModeBar": map_view, "displaylogo": False, "scrollZoom": False},
    )


def download_csv(data: pd.DataFrame, *, label: str, filename: str) -> None:
    st.download_button(
        label,
        data.to_csv(index=False).encode("utf-8"),
        filename,
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )


def node_link(node_name: str, label: str = "Open node profile") -> None:
    st.page_link(
        PROFILE,
        label=label,
        icon=":material/arrow_forward:",
        query_params={"node": node_name},
    )


def score_table(
    rows: pd.DataFrame, *, height: int | str = "auto", show_status: bool = True
) -> None:
    columns = ["node_name", "prob", "status"] if show_status else ["node_name", "prob"]
    st.dataframe(
        rows[columns],
        hide_index=True,
        height=height,
        column_config={
            "node_name": st.column_config.TextColumn("Node", width="medium"),
            "prob": st.column_config.NumberColumn("Score", format="percent", width="small"),
            "status": "Cutoff status",
        },
        alt="Nodes ranked by calibrated stress probability",
    )
