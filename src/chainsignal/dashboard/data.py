"""Read the published dashboard inputs and derive historical views."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from chainsignal.config import Node, load_config, nodes, project_root
from chainsignal.eval.economics import episode_frame

REPORT_FILES = (
    "test_predictions.parquet",
    "event_predictions.parquet",
    "event_backtest.csv",
    "event_value.csv",
    "threshold_frontier.csv",
    "model_metrics.csv",
    "feature_importance.csv",
    "pr_curve.csv",
    "run_metadata.json",
    "economics.json",
)


@dataclass(frozen=True)
class DashboardData:
    test: pd.DataFrame
    activity: pd.DataFrame
    events: pd.DataFrame
    event_summary: pd.DataFrame
    event_value: pd.DataFrame
    frontier: pd.DataFrame
    metrics: pd.DataFrame
    importance: pd.DataFrame
    pr_curve: pd.DataFrame
    metadata: dict[str, Any]
    economics: dict[str, Any]
    config: dict[str, Any]
    nodes: dict[str, Node]

    @property
    def cutoff(self) -> float:
        return float(self.metadata["threshold"])

    @property
    def date_bounds(self) -> tuple[date, date]:
        dates = self.test["date"]
        return dates.min().date(), dates.max().date()

    @property
    def champion_metrics(self) -> pd.Series:
        is_champion = self.metrics["model"].eq(self.metadata["champion"])
        return self.metrics.loc[is_champion & self.metrics["split"].eq("test")].iloc[0]


def load_dashboard() -> DashboardData:
    root = project_root()
    paths = [
        *(root / "reports" / name for name in REPORT_FILES),
        root / "data/processed/features.parquet",
        root / "configs/base.yaml",
        root / "configs/node_coordinates.csv",
    ]
    missing = [path.relative_to(root).as_posix() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing dashboard files: " + ", ".join(missing))
    return _read_dashboard(root, tuple(path.stat().st_mtime_ns for path in paths))


@st.cache_data(show_spinner=False, max_entries=2)
def _read_dashboard(root: Path, file_versions: tuple[int, ...]) -> DashboardData:
    """Cache the snapshot until one of its source files changes."""
    reports = root / "reports"
    config = load_config(root / "configs/base.yaml")
    return DashboardData(
        test=pd.read_parquet(reports / "test_predictions.parquet"),
        activity=pd.read_parquet(
            root / "data/processed/features.parquet",
            columns=["date", "node_id", "value", "mean_7", "median_28", "ratio_7"],
        ),
        events=pd.read_parquet(reports / "event_predictions.parquet"),
        event_summary=pd.read_csv(reports / "event_backtest.csv"),
        event_value=pd.read_csv(reports / "event_value.csv"),
        frontier=pd.read_csv(reports / "threshold_frontier.csv"),
        metrics=pd.read_csv(reports / "model_metrics.csv"),
        importance=pd.read_csv(reports / "feature_importance.csv"),
        pr_curve=pd.read_csv(reports / "pr_curve.csv"),
        metadata=json.loads((reports / "run_metadata.json").read_text(encoding="utf-8")),
        economics=json.loads((reports / "economics.json").read_text(encoding="utf-8")),
        config=config,
        nodes={node.id: node for node in nodes(config)},
    )


def corridor_snapshot(data: DashboardData, selected: date, cutoff: float) -> pd.DataFrame:
    """Join scores onto the whole configured network, including unscored nodes."""
    nodes_frame = pd.DataFrame(
        [
            {
                "node_id": node.id,
                "node_name": node.name,
                "kind": node.kind,
                "region": node.region,
                "lat": node.lat,
                "lon": node.lon,
            }
            for node in data.nodes.values()
        ]
    )
    scores = data.test.loc[
        data.test["date"].eq(pd.Timestamp(selected)), ["node_id", "prob", "ratio_7", "value"]
    ]
    snapshot = nodes_frame.merge(scores, on="node_id", how="left", validate="one_to_one")
    snapshot["flagged"] = snapshot["prob"].ge(cutoff)
    snapshot["status"] = "Below cutoff"
    snapshot.loc[snapshot["flagged"], "status"] = "At or above cutoff"
    snapshot.loc[snapshot["prob"].isna(), "status"] = "No score"
    return snapshot.sort_values(["prob", "node_name"], ascending=[False, True], ignore_index=True)


def weekly_rates(test: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    return (
        test.assign(
            week=test["date"].dt.to_period("W-SUN").dt.start_time,
            flagged=test["prob"].ge(cutoff),
        )
        .groupby("week", as_index=False)
        .agg(alert_rate=("flagged", "mean"), stress_rate=("label", "mean"))
    )


@st.cache_data(show_spinner=False, max_entries=24)
def review_episodes(test: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    episodes = episode_frame(test, cutoff)
    # A review applies to this policy and episode window, independent of the table filters.
    episodes["episode_id"] = [
        f"{node}|{start:%Y-%m-%d}|{end:%Y-%m-%d}|{cutoff:.17g}"
        for node, start, end in episodes[["node_id", "start", "end"]].itertuples(
            index=False, name=None
        )
    ]
    return episodes


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    alert_days: int
    episodes: int
    hit_episodes: int
    precision: float | None
    recall: float | None
    episode_precision: float | None


def operating_point(test: pd.DataFrame, cutoff: float) -> OperatingPoint:
    alerts = test.loc[test["prob"].ge(cutoff), "label"]
    positive_days = int(test["label"].sum())
    true_alerts = int(alerts.sum())
    episodes = review_episodes(test, cutoff)
    hits = int(episodes["hit"].sum())
    return OperatingPoint(
        threshold=cutoff,
        alert_days=len(alerts),
        episodes=len(episodes),
        hit_episodes=hits,
        precision=true_alerts / len(alerts) if len(alerts) else None,
        recall=true_alerts / positive_days if positive_days else None,
        episode_precision=hits / len(episodes) if len(episodes) else None,
    )
