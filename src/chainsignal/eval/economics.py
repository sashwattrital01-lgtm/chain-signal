"""Alert economics: episode de-duplication, review cost, and event value."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chainsignal.models.metrics import classification_metrics


def episode_frame(frame: pd.DataFrame, threshold: float, *, gap_days: int = 7) -> pd.DataFrame:
    """Collapse consecutive alert days into reviewable episodes.

    A new episode starts after ``gap_days`` calendar days without an alert.
    An episode is a hit when any label in its first ``gap_days`` calendar days
    is positive, which matches the forward-looking target.
    """
    columns = [
        "node_id",
        "node_name",
        "kind",
        "region",
        "start",
        "end",
        "days",
        "max_prob",
        "max_ratio",
        "hit",
        "active_events",
    ]
    alerts = frame[frame["prob"] >= threshold].sort_values(["node_id", "date"]).copy()
    if alerts.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    for node_id, group in alerts.groupby("node_id", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        gap = group["date"].diff().dt.days.fillna(gap_days + 1)
        starts = np.flatnonzero(gap >= gap_days)
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(group)
            window = group.iloc[start:end]
            first = window.iloc[0]
            start_date = first["date"]
            label_window = frame[
                (frame["node_id"] == node_id)
                & (frame["date"] >= start_date)
                & (frame["date"] <= start_date + pd.Timedelta(days=gap_days - 1))
            ]
            rows.append(
                {
                    "node_id": node_id,
                    "node_name": first["node_name"],
                    "kind": first["kind"],
                    "region": first["region"],
                    "start": start_date,
                    "end": window["date"].max(),
                    "days": int((window["date"].max() - start_date).days) + 1,
                    "max_prob": float(window["prob"].max()),
                    "max_ratio": float(window["ratio_7"].min()),
                    "hit": int(label_window["label"].fillna(0).max() > 0),
                    "active_events": int(window["active_events"].max()),
                }
            )
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values("start", ascending=False)
        .reset_index(drop=True)
    )


def alert_episodes(
    frame: pd.DataFrame, threshold: float, *, gap_days: int = 7
) -> tuple[int, int, float]:
    """Return ``(episodes, hit_episodes, episode_precision)``."""
    episodes = episode_frame(frame, threshold, gap_days=gap_days)
    if episodes.empty:
        return 0, 0, float("nan")
    hits = int(episodes["hit"].sum())
    return len(episodes), hits, hits / len(episodes)


def threshold_sweep(
    frame: pd.DataFrame,
    thresholds: list[float],
    *,
    alert_review_cost_usd: float,
) -> pd.DataFrame:
    """Score alert volume, precision, and review cost across cutoffs."""
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        metrics = classification_metrics(
            frame["label"].astype(int).to_numpy(),
            frame["prob"].to_numpy(),
            threshold,
        )
        episodes, hits, episode_precision = alert_episodes(frame, threshold)
        rows.append(
            {
                "threshold": threshold,
                "alert_days": metrics["alerts"],
                "alert_rate": metrics["alert_rate"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "episodes": episodes,
                "hit_episodes": hits,
                "episode_precision": episode_precision,
                "review_cost_usd": episodes * alert_review_cost_usd,
                "review_cost_per_hit_usd": (
                    episodes * alert_review_cost_usd / hits if hits else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def event_value_table(
    event_summary: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Value detected events from actionable lead time and protected exposure.

    The model is deliberately conservative and illustrative: it assumes only the
    reroutable share of daily freight exposure can be protected, applies the
    expedite-premium and stockout-margin rates as the loss rate, and caps the
    protected disruption at 14 days. It is not a measured P&L.
    """
    economics = config["economics"]
    daily_exposure = float(economics["annual_freight_exposure_usd"]) / 365.0
    reroutable = float(economics["reroutable_share"])
    loss_rate = float(economics["expedite_premium"]) + float(economics["stockout_margin_loss"])
    review_cost = float(economics["alert_review_cost_usd"])
    min_lead = int(economics["assumed_lead_days"])
    max_protected_days = 14

    rows: list[dict[str, Any]] = []
    for event_id, group in event_summary.groupby("event_id", sort=False):
        corridor = group[group["kind"] == "corridor"]
        nodes = group[group["kind"] != "corridor"]
        detected = int(corridor["detected"].max()) if not corridor.empty else 0
        lead = (
            float(nodes["lead_days_trough"].max())
            if nodes["lead_days_trough"].notna().any()
            else np.nan
        )
        start = pd.Timestamp(group["event_start"].iloc[0])
        end = pd.Timestamp(group["event_end"].iloc[0])
        duration = (end - start).days + 1
        protected_days = (
            min(duration, max_protected_days)
            if detected and pd.notna(lead) and lead >= min_lead
            else 0
        )
        protected_value = (
            daily_exposure * reroutable * loss_rate * protected_days if protected_days else 0.0
        )
        alert_days = int(corridor["alert_days_in_event"].iloc[0]) if not corridor.empty else 0
        episodes = int(np.ceil(alert_days / 7)) if alert_days else 0
        cost = episodes * review_cost
        rows.append(
            {
                "event_id": event_id,
                "event_name": group["event_name"].iloc[0],
                "event_start": start.date().isoformat(),
                "event_end": end.date().isoformat(),
                "event_days": duration,
                "detected": detected,
                "detection_latency_days": float(corridor["detection_latency_days"].iloc[0])
                if not corridor.empty
                else np.nan,
                "lead_days_trough": lead,
                "protected_days": protected_days,
                "protected_value_usd": protected_value,
                "alert_days": alert_days,
                "alert_episodes": episodes,
                "review_cost_usd": cost,
                "net_value_usd": protected_value - cost,
            }
        )
    return pd.DataFrame(rows)


def run_economics(
    config: dict[str, Any],
    test_predictions: pd.DataFrame,
    event_summary: pd.DataFrame,
    *,
    threshold: float,
    output_dir: Path,
) -> dict[str, Any]:
    """Write the threshold frontier and event value table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    economics = config["economics"]
    thresholds = sorted(
        {
            0.05,
            0.08,
            0.10,
            0.11,
            0.12,
            0.125,
            0.15,
            0.20,
            0.30,
            0.40,
            0.50,
            0.70,
            0.90,
            float(threshold),
        }
    )
    sweep = threshold_sweep(
        test_predictions,
        thresholds,
        alert_review_cost_usd=float(economics["alert_review_cost_usd"]),
    )
    sweep.to_csv(output_dir / "threshold_frontier.csv", index=False)

    events = event_value_table(event_summary, config)
    events.to_csv(output_dir / "event_value.csv", index=False)

    selected = sweep.iloc[(sweep["threshold"] - float(threshold)).abs().argmin()]
    at_125 = sweep.iloc[(sweep["threshold"] - 0.125).abs().argmin()]
    metadata = {
        "test_threshold": float(selected["threshold"]),
        "test_alert_days": int(selected["alert_days"]),
        "test_alert_rate": float(selected["alert_rate"]),
        "test_precision": float(selected["precision"]),
        "test_recall": float(selected["recall"]),
        "test_episodes": int(selected["episodes"]),
        "test_hit_episodes": int(selected["hit_episodes"]),
        "test_episode_precision": float(selected["episode_precision"]),
        "test_review_cost_usd": float(selected["review_cost_usd"]),
        "test_alert_days_at_0_125": int(at_125["alert_days"]),
        "test_episodes_at_0_125": int(at_125["episodes"]),
        "test_episode_precision_at_0_125": float(at_125["episode_precision"]),
        "test_review_cost_at_0_125_usd": float(at_125["review_cost_usd"]),
        "events_detected": int(events["detected"].sum()),
        "events_total": int(len(events)),
        "event_net_value_usd": float(events["net_value_usd"].sum()),
        "event_protected_value_usd": float(events["protected_value_usd"].sum()),
        "event_review_cost_usd": float(events["review_cost_usd"].sum()),
        "assumptions": {
            "annual_freight_exposure_usd": economics["annual_freight_exposure_usd"],
            "reroutable_share": economics["reroutable_share"],
            "loss_rate": economics["expedite_premium"] + economics["stockout_margin_loss"],
            "alert_review_cost_usd": economics["alert_review_cost_usd"],
            "min_lead_days": economics["assumed_lead_days"],
            "max_protected_days": 14,
        },
    }
    (output_dir / "economics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
