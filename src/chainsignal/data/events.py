"""Normalise PortWatch disruption events into a node-day event panel."""

from __future__ import annotations

import pandas as pd


def explode_affected_ports(disruptions: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (event, affected port) pair."""
    columns = [
        "eventid",
        "eventtype",
        "eventname",
        "alertlevel",
        "country",
        "fromdate",
        "todate",
        "severitytext",
        "node_id",
    ]
    if disruptions.empty:
        return pd.DataFrame(columns=columns)
    frame = disruptions.copy()
    frame["affectedports"] = frame["affectedports"].fillna("")
    frame = frame.assign(node_id=frame["affectedports"].str.split(";")).explode("node_id")
    frame["node_id"] = frame["node_id"].str.strip()
    frame = frame[frame["node_id"].str.startswith("port")]
    return frame[columns].reset_index(drop=True)


def event_day_panel(
    events_by_node: pd.DataFrame,
    *,
    start: str,
    end: str,
    node_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Expand events into a complete node-day panel.

    ``active_events`` counts hazards in force on the day. ``events_last_7d``
    counts hazard starts in the trailing week. Both are known at date t and are
    therefore safe features for a forward-looking target.
    """
    dates = pd.date_range(start, end, freq="D")
    if node_ids is None:
        node_ids = sorted(events_by_node["node_id"].unique().tolist())
    grid = pd.MultiIndex.from_product([dates, node_ids], names=["date", "node_id"]).to_frame(
        index=False
    )
    if events_by_node.empty:
        grid["active_events"] = 0
        grid["events_last_7d"] = 0
        grid["max_alert_rank"] = 0
        return grid

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    active_rows: list[tuple[pd.Timestamp, str, int]] = []
    recent_rows: list[tuple[pd.Timestamp, str]] = []
    for event in events_by_node.itertuples(index=False):
        from_date = max(pd.Timestamp(event.fromdate), start_ts)
        to_date = min(pd.Timestamp(event.todate), end_ts)
        if from_date <= to_date:
            rank = 2 if str(event.alertlevel).upper() == "RED" else 1
            for day in pd.date_range(from_date, to_date, freq="D"):
                active_rows.append((day, event.node_id, rank))
        recent_end = min(from_date + pd.Timedelta(days=7), end_ts)
        if from_date <= recent_end:
            for day in pd.date_range(from_date, recent_end, freq="D"):
                recent_rows.append((day, event.node_id))

    if active_rows:
        active = (
            pd.DataFrame(active_rows, columns=["date", "node_id", "alert_rank"])
            .groupby(["date", "node_id"], as_index=False)
            .agg(
                active_events=("alert_rank", "size"),
                max_alert_rank=("alert_rank", "max"),
            )
        )
    else:
        active = pd.DataFrame(columns=["date", "node_id", "active_events", "max_alert_rank"])
    if recent_rows:
        recent = (
            pd.DataFrame(recent_rows, columns=["date", "node_id"])
            .groupby(["date", "node_id"], as_index=False)
            .size()
            .rename(columns={"size": "events_last_7d"})
        )
    else:
        recent = pd.DataFrame(columns=["date", "node_id", "events_last_7d"])

    panel = grid.merge(active, on=["date", "node_id"], how="left").merge(
        recent, on=["date", "node_id"], how="left"
    )
    for column in ("active_events", "events_last_7d", "max_alert_rank"):
        panel[column] = panel[column].fillna(0).astype(int)
    return panel
