"""Build the node-day feature matrix and forward stress label."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chainsignal.config import Node
from chainsignal.config import nodes as config_nodes
from chainsignal.data.events import event_day_panel, explode_affected_ports
from chainsignal.features.graph import graph_metrics, route_risk_features

CNY_DATES = [
    "2019-02-05",
    "2020-01-25",
    "2021-02-12",
    "2022-02-01",
    "2023-01-22",
    "2024-02-10",
    "2025-01-29",
    "2026-02-17",
]

REGIONS = [
    "China",
    "Southeast Asia",
    "South Asia",
    "Middle East",
    "Europe",
    "East Asia",
    "Chokepoint",
]

NON_FEATURE_COLUMNS = {
    "date",
    "node_id",
    "node_name",
    "kind",
    "region",
    "value",
    "label",
    "severity",
    "split",
    "fwd_mean",
    "baseline28",
}


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return (numerator / denominator).replace([np.inf, -np.inf], np.nan)


def _calendar_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    frame = pd.DataFrame({"date": dates})
    cny = pd.to_datetime(CNY_DATES)
    day_values = frame["date"].to_numpy()
    distances = np.abs(day_values[:, None] - cny.to_numpy()[None, :])
    nearest = distances.argmin(axis=1)
    days_to_cny = ((day_values - cny.to_numpy()[nearest]) / np.timedelta64(1, "D")).astype(float)
    frame["days_to_cny"] = np.clip(days_to_cny, -90, 90)
    frame["is_cny_window"] = (np.abs(days_to_cny) <= 10).astype(int)
    frame["is_golden_week"] = ((frame["date"].dt.month == 10) & (frame["date"].dt.day <= 7)).astype(
        int
    )
    frame["is_year_end"] = (
        ((frame["date"].dt.month == 12) & (frame["date"].dt.day >= 20))
        | ((frame["date"].dt.month == 1) & (frame["date"].dt.day <= 5))
    ).astype(int)
    day_of_year = frame["date"].dt.dayofyear
    frame["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return frame


def _node_features(
    node: Node,
    panel: pd.DataFrame,
    pageviews: pd.DataFrame,
    dates: pd.DatetimeIndex,
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    source = panel[panel["node_id"] == node.id].set_index("date")["value"]
    value = source.reindex(dates).astype(float)
    value = value.interpolate(method="linear", limit=2).ffill(limit=2)
    # Align to the frame's RangeIndex; a DatetimeIndex would make every
    # subsequent Series assignment align to NaN.
    value = value.reset_index(drop=True)

    frame = pd.DataFrame({"date": dates, "value": value})
    frame = frame.merge(calendar, on="date", how="left")

    log_value = np.log1p(value.clip(lower=0))
    mean_7 = value.rolling(7, min_periods=5).mean()
    mean_14 = value.rolling(14, min_periods=8).mean()
    mean_28 = value.rolling(28, min_periods=14).mean()
    median_28 = value.rolling(28, min_periods=14).median()
    std_28 = value.rolling(28, min_periods=14).std()
    mad_28 = value.rolling(28, min_periods=14).apply(
        lambda window: np.median(np.abs(window - np.median(window))), raw=True
    )
    max_7 = value.rolling(7, min_periods=5).max()
    min_7 = value.rolling(7, min_periods=5).min()

    epsilon = 1e-3
    frame["log_value"] = log_value
    frame["mean_7"] = mean_7
    frame["mean_14"] = mean_14
    frame["mean_28"] = mean_28
    frame["median_28"] = median_28
    frame["std_28"] = std_28
    frame["mad_28"] = mad_28
    frame["ratio_7"] = _safe_ratio(mean_7, median_28).clip(0, 3)
    frame["ratio_14"] = _safe_ratio(mean_14, median_28).clip(0, 3)
    frame["ratio_28"] = _safe_ratio(mean_28, median_28).clip(0, 3)
    frame["z_1"] = ((value - median_28) / (1.4826 * mad_28 + epsilon)).clip(-8, 8)
    frame["z_7"] = ((mean_7 - median_28) / (1.4826 * mad_28 + epsilon)).clip(-8, 8)
    frame["z_14"] = ((mean_14 - median_28) / (1.4826 * mad_28 + epsilon)).clip(-8, 8)
    frame["momentum_7"] = _safe_ratio(mean_7, mean_7.shift(7) + epsilon).sub(1)
    frame["momentum_7"] = frame["momentum_7"].clip(-1, 2)
    frame["momentum_28"] = _safe_ratio(mean_28, mean_28.shift(28) + epsilon).sub(1)
    frame["momentum_28"] = frame["momentum_28"].clip(-1, 2)
    frame["volatility_28"] = _safe_ratio(std_28, mean_28).clip(0, 2)
    frame["range_7"] = _safe_ratio(max_7 - min_7, median_28 + epsilon).clip(0, 3)
    frame["zero_days_7"] = (value <= 0).rolling(7, min_periods=5).sum()
    frame["node_hist_mean_log"] = log_value.shift(1).expanding(min_periods=28).mean()
    frame["node_hist_std_log"] = log_value.shift(1).expanding(min_periods=28).std()
    frame["node_days_observed"] = value.notna().cumsum().astype(float)

    views = (
        pageviews[pageviews["node_id"] == node.id]
        .set_index("date")["views"]
        .reindex(dates)
        .fillna(0)
        .astype(float)
        .reset_index(drop=True)
    )
    log_views = np.log1p(views.clip(lower=0))
    views_mean_7 = views.rolling(7, min_periods=5).mean()
    views_median_28 = views.rolling(28, min_periods=14).median()
    views_mad_28 = views.rolling(28, min_periods=14).apply(
        lambda window: np.median(np.abs(window - np.median(window))), raw=True
    )
    views_max_3 = views.rolling(3, min_periods=2).max()
    frame["log_views"] = log_views
    frame["attention_z_7"] = (
        (views_mean_7 - views_median_28) / (1.4826 * views_mad_28 + 1.0)
    ).clip(-8, 8)
    frame["attention_spike"] = (views_max_3 / (views_median_28 + 1.0)).clip(0, 20)
    frame["attention_trend"] = _safe_ratio(
        views_mean_7, views.rolling(28, min_periods=14).mean() + 1.0
    ).clip(0, 5)

    frame["node_id"] = node.id
    frame["node_name"] = node.name
    frame["kind"] = node.kind
    frame["region"] = node.region
    frame["is_chokepoint"] = int(node.kind == "chokepoint")
    for region in REGIONS:
        frame[f"region_{region}"] = int(node.region == region)
    return frame


def _labels(frame: pd.DataFrame, labels: dict[str, Any]) -> pd.DataFrame:
    horizon = int(labels["horizon_days"])
    lookback = int(labels["lookback_days"])
    drop = float(labels["drop_threshold"])
    min_level = float(labels["min_level"])
    baseline = frame["value"].rolling(lookback, min_periods=14).median().shift(1)
    forward = frame["value"].rolling(horizon, min_periods=horizon).mean().shift(-horizon)
    valid = baseline >= min_level
    valid_forward = forward.notna()
    label = ((forward <= (1 - drop) * baseline) & valid & valid_forward).astype(float)
    label[~valid | ~valid_forward] = np.nan
    frame["baseline28"] = baseline
    frame["fwd_mean"] = forward
    frame["severity"] = (forward / baseline.replace(0, np.nan) - 1).clip(-1, 1)
    frame["label"] = label
    return frame


def build_features(
    panel: pd.DataFrame,
    pageviews: pd.DataFrame,
    disruptions: pd.DataFrame,
    config: dict[str, Any],
    *,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Build the full feature matrix, feature list, and graph metrics table."""
    node_list = config_nodes(config)
    start = config["project"]["start_date"]
    end = config["project"]["end_date"]
    dates = pd.date_range(start, end, freq="D")
    calendar = _calendar_frame(dates)

    frames = [_node_features(node, panel, pageviews, dates, calendar) for node in node_list]
    features = pd.concat(frames, ignore_index=True)

    events_by_node = explode_affected_ports(disruptions)
    events_by_node = events_by_node[events_by_node["node_id"].isin([node.id for node in node_list])]
    event_panel = event_day_panel(
        events_by_node, start=start, end=end, node_ids=[node.id for node in node_list]
    )
    features = features.merge(event_panel, on=["date", "node_id"], how="left")
    for column in ("active_events", "events_last_7d", "max_alert_rank"):
        features[column] = features[column].fillna(0).astype(int)

    graph_frame = graph_metrics(node_list)
    features = features.merge(graph_frame, on="node_id", how="left")

    risk = route_risk_features(features, node_list)
    features = features.merge(risk, on=["date", "node_id"], how="left")

    features = features.sort_values(["node_id", "date"]).reset_index(drop=True)
    labeled = [
        _labels(group.copy(), config["labels"])
        for _, group in features.groupby("node_id", sort=False)
    ]
    features = pd.concat(labeled, ignore_index=True)
    features = features.sort_values(["node_id", "date"]).reset_index(drop=True)

    splits = config["splits"]
    train_end = pd.Timestamp(splits["train_end"])
    calib_end = pd.Timestamp(splits["calib_end"])
    valid_end = pd.Timestamp(splits["valid_end"])
    features["split"] = np.select(
        [
            features["date"] <= train_end,
            features["date"] <= calib_end,
            features["date"] <= valid_end,
        ],
        ["train", "calib", "policy"],
        default="test",
    )

    feature_columns = [
        column
        for column in features.columns
        if column not in NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(features[column])
    ]
    feature_columns = [column for column in feature_columns if features[column].notna().any()]
    features[feature_columns] = features[feature_columns].replace([np.inf, -np.inf], np.nan)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        features.to_parquet(output_dir / "features.parquet", index=False)
        graph_frame.to_csv(output_dir / "graph_metrics.csv", index=False)
        (output_dir / "feature_columns.json").write_text(
            json.dumps(feature_columns, indent=2), encoding="utf-8"
        )
    return features, feature_columns, graph_frame
