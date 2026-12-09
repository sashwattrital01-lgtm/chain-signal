"""Plotly charts for the corridor dashboard."""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
import plotly.graph_objects as go

from chainsignal.config import project_root
from chainsignal.dashboard.ui import AMBER, BLUE, GRID, INK, MUTED, TEAL, pct

OCEAN = "#0C2039"
LAND = "#1D3855"
MAP_TEXT = "#D3E8FC"
MAP_SERIES = (
    ("Below cutoff", "#70C6FC"),
    ("At or above cutoff", "#FFC06E"),
    ("No score", "#9CB0C5"),
)

# Waypoints trace the schematic main lane via Malacca, Suez, and Gibraltar.
MAIN_LANE = (
    (121.64, 31.19),
    (125, 26),
    (121, 22),
    (114, 14),
    (109, 6),
    (104.2, 1.4),
    (99.3, 4.9),
    (94, 7),
    (83, 5),
    (76, 6),
    (60, 11),
    (49, 13.8),
    (43.4, 12.6),
    (39, 18),
    (35.5, 24),
    (32.5, 30),
    (32.4, 31.7),
    (27, 34),
    (17, 35),
    (5, 37),
    (-5.7, 35.9),
    (-9.8, 37),
    (-10.5, 44),
    (-5.8, 48.6),
    (0.4, 50.1),
    (4.1, 51.9),
)


def style(figure: go.Figure, *, height: int = 300) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 6, "r": 16, "t": 36, "b": 6},
        font={"family": "system-ui, sans-serif", "size": 12, "color": MUTED},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return figure


@lru_cache(maxsize=1)
def _land_coordinates() -> tuple[list[float | None], list[float | None]]:
    path = project_root() / "configs/corridor_land.json"
    rings = json.loads(path.read_text(encoding="utf-8"))["rings"]
    longitude: list[float | None] = []
    latitude: list[float | None] = []
    for ring in rings:
        x, y = zip(*ring, strict=True)
        longitude.extend([*x, None])
        latitude.extend([*y, None])
    return longitude, latitude


def corridor_map(snapshot: pd.DataFrame, *, height: int) -> go.Figure:
    x, y = _land_coordinates()
    figure = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            fill="toself",
            fillcolor=LAND,
            line={"color": "#37546E", "width": 0.65},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    x, y = zip(*MAIN_LANE, strict=True)
    figure.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line={"color": "#5986AD", "width": 1.7, "dash": "dot"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for status, color in MAP_SERIES:
        nodes = snapshot.loc[snapshot["status"].eq(status)]
        if nodes.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=nodes["lon"],
                y=nodes["lat"],
                text=nodes["node_name"],
                customdata=list(
                    zip(
                        nodes["kind"].str.capitalize(),
                        nodes["prob"].map(pct),
                        nodes["ratio_7"].map(pct),
                        strict=True,
                    )
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>%{customdata[0]} · "
                    + status
                    + "<br>Stress probability %{customdata[1]}"
                    "<br>7-day activity ratio %{customdata[2]}<extra></extra>"
                ),
                mode="markers",
                name=status,
                marker={
                    "size": 11 if status == "At or above cutoff" else 9,
                    "symbol": nodes["kind"]
                    .map({"port": "circle", "chokepoint": "diamond"})
                    .tolist(),
                    "color": color,
                    "line": {"color": OCEAN, "width": 1.15},
                },
            )
        )

    figure.update_layout(
        height=height,
        dragmode="pan",
        plot_bgcolor=OCEAN,
        paper_bgcolor=OCEAN,
        margin={"l": 0, "r": 0, "t": 18, "b": 44},
        font={"family": "system-ui, sans-serif", "size": 11, "color": MAP_TEXT},
        legend={"orientation": "h", "yanchor": "top", "y": 0, "x": 0.02, "itemclick": False},
        hoverlabel={"bgcolor": OCEAN, "font_color": MAP_TEXT},
        xaxis={
            "range": [-16, 135],
            "dtick": 20,
            "gridcolor": "#203A54",
            "showticklabels": False,
            "zeroline": False,
        },
        yaxis={
            "range": [-39, 58],
            "dtick": 15,
            "gridcolor": "#203A54",
            "showticklabels": False,
            "zeroline": False,
        },
    )
    return figure


def weekly_chart(weekly: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for column, label, color in (
        ("alert_rate", "Flagged", BLUE),
        ("stress_rate", "Observed stress label", TEAL),
    ):
        figure.add_scatter(
            x=weekly["week"],
            y=weekly[column],
            name=label,
            mode="lines",
            line={"color": color, "width": 2.4},
            hovertemplate="%{y:.1%}<extra>" + label + "</extra>",
        )
    figure.update_xaxes(tickformat="%b %Y", hoverformat="%d %b %Y")
    figure.update_yaxes(tickformat=".0%", rangemode="tozero", title="Share of node-days")
    return style(figure, height=290)


def score_history(frame: pd.DataFrame, threshold: float, *, height: int = 280) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=frame["date"],
            y=frame["prob"],
            mode="lines+markers" if frame["prob"].count() == 1 else "lines",
            name="Stress probability",
            line={"color": BLUE, "width": 2.4},
            hovertemplate="%{y:.2%}<extra>Stress probability</extra>",
        )
    )
    alerts = frame.loc[frame["prob"].ge(threshold)]
    if len(alerts):
        figure.add_scatter(
            x=alerts["date"],
            y=alerts["prob"],
            mode="markers",
            name="Alert",
            marker={"color": AMBER, "size": 6},
            hoverinfo="skip",
        )
    figure.add_hline(y=threshold, line={"color": AMBER, "dash": "dash", "width": 1.4})
    limit = max(threshold, frame["prob"].max(), 0.05)
    figure.update_yaxes(tickformat=".0%", range=[0, min(1.05, limit * 1.15)])
    figure.update_xaxes(hoverformat="%d %b %Y")
    figure.update_layout(showlegend=False)
    return style(figure, height=height)


def activity_history(frame: pd.DataFrame, units: str) -> go.Figure:
    figure = go.Figure()
    for column, label, color, dash in (
        ("value", "Daily count", "#93ADC8", "dot"),
        ("mean_7", "7-day mean", TEAL, "solid"),
        ("median_28", "28-day median", INK, "dash"),
    ):
        figure.add_scatter(
            x=frame["date"],
            y=frame[column],
            name=label,
            mode="lines+markers" if frame[column].count() == 1 else "lines",
            line={"color": color, "dash": dash, "width": 2},
            hovertemplate="%{y:.1f}<extra>" + label + "</extra>",
        )
    figure.update_yaxes(title=units, rangemode="tozero")
    figure.update_xaxes(hoverformat="%d %b %Y")
    return style(figure, height=280)
