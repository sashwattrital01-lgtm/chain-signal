"""Prequential event backtest: train only on data available before each shock."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chainsignal.config import nodes as config_nodes
from chainsignal.models.train import _gbm, fit_bundle


def _event_frame(
    features: pd.DataFrame, event: dict[str, Any], *, buffer_days: int = 21
) -> pd.DataFrame:
    start = pd.Timestamp(event["start"])
    end = pd.Timestamp(event["end"])
    window_start = start - pd.Timedelta(days=buffer_days)
    window_end = end + pd.Timedelta(days=14)
    return features[(features["date"] >= window_start) & (features["date"] <= window_end)].copy()


def run_prequential_backtest(
    config: dict[str, Any],
    features: pd.DataFrame,
    feature_columns: list[str],
    *,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit one model per event using only data before the event, then replay it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    node_lookup = {node.id: node for node in config_nodes(config)}
    summaries: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []

    for event in config["events"]:
        start = pd.Timestamp(event["start"])
        # Labels look seven days ahead, so both windows end before the event
        # with a buffer that prevents any forward label from reaching it.
        calib_end = start - pd.Timedelta(days=30)
        calib_start = calib_end - pd.Timedelta(days=120)
        train = features[(features["date"] <= calib_start) & features["label"].notna()].copy()
        calib = features[
            (features["date"] > calib_start)
            & (features["date"] <= calib_end)
            & features["label"].notna()
        ].copy()
        if len(train) < 1000 or len(calib) < 200:
            raise ValueError(f"Not enough history for event {event['id']}")

        bundle = fit_bundle(
            f"prequential:{event['id']}",
            _gbm(config, balanced=True),
            train,
            calib,
            feature_columns,
        )
        # Set the operating point on the pre-event calibration window only.
        calib_scores = bundle.predict_score(calib)
        from chainsignal.models.metrics import choose_threshold

        threshold, threshold_rule = choose_threshold(
            calib["label"].astype(int).to_numpy(),
            calib_scores,
            target_precision=0.50,
        )
        bundle.threshold = threshold
        bundle.threshold_rule = threshold_rule

        window = _event_frame(features, event)
        window["prob"] = bundle.predict_score(window)
        window["alert"] = (window["prob"] >= threshold).astype(int)
        window["event_id"] = event["id"]
        prediction_frames.append(
            window[
                [
                    "event_id",
                    "date",
                    "node_id",
                    "node_name",
                    "kind",
                    "value",
                    "fwd_mean",
                    "label",
                    "prob",
                    "alert",
                    "ratio_7",
                    "z_7",
                    "route_risk_max",
                    "attention_z_7",
                    "active_events",
                ]
            ]
        )

        for node_id in event["nodes"]:
            node_frame = window[window["node_id"] == node_id].sort_values("date")
            if node_frame.empty:
                continue
            eval_start = start
            eval_end = pd.Timestamp(event["end"])
            in_event = node_frame[
                (node_frame["date"] >= eval_start) & (node_frame["date"] <= eval_end)
            ]
            pre_event = node_frame[node_frame["date"] < eval_start]
            alerts = in_event[in_event["alert"] == 1]
            first_alert = alerts["date"].min() if not alerts.empty else pd.NaT
            pre_window = node_frame[
                (node_frame["date"] < eval_start)
                & (node_frame["date"] >= eval_start - pd.Timedelta(days=30))
            ]
            pre_alerts = pre_window[pre_window["alert"] == 1]
            first_pre_alert = pre_alerts["date"].min() if not pre_alerts.empty else pd.NaT
            trough_row = in_event.loc[in_event["fwd_mean"].idxmin()] if not in_event.empty else None
            trough_date = trough_row["date"] if trough_row is not None else pd.NaT
            lead_start = (eval_start - first_alert).days if pd.notna(first_alert) else np.nan
            detection_latency = (first_alert - eval_start).days if pd.notna(first_alert) else np.nan
            pre_lead = (eval_start - first_pre_alert).days if pd.notna(first_pre_alert) else np.nan
            lead_trough = (trough_date - first_alert).days if pd.notna(first_alert) else np.nan
            node = node_lookup.get(node_id)
            summaries.append(
                {
                    "event_id": event["id"],
                    "event_name": event["name"],
                    "node_id": node_id,
                    "node_name": node.name if node else node_id,
                    "kind": node.kind if node else "",
                    "event_start": eval_start.date().isoformat(),
                    "event_end": eval_end.date().isoformat(),
                    "threshold": threshold,
                    "threshold_rule": threshold_rule,
                    "first_alert": first_alert.date().isoformat() if pd.notna(first_alert) else "",
                    "first_pre_alert": first_pre_alert.date().isoformat()
                    if pd.notna(first_pre_alert)
                    else "",
                    "pre_event_lead_days": pre_lead,
                    "detected": int(pd.notna(first_alert)),
                    "detection_latency_days": detection_latency,
                    "lead_days_start": lead_start,
                    "trough_date": trough_date.date().isoformat() if pd.notna(trough_date) else "",
                    "lead_days_trough": lead_trough,
                    "alert_days_in_event": int(len(alerts)),
                    "precision_in_event": float(in_event[in_event["alert"] == 1]["label"].mean())
                    if len(alerts)
                    else np.nan,
                    "max_prob_before_start": float(pre_event["prob"].max())
                    if not pre_event.empty
                    else np.nan,
                    "max_prob_in_event": float(in_event["prob"].max())
                    if not in_event.empty
                    else np.nan,
                }
            )

        # Corridor-level first alert across the event nodes.
        event_nodes = window[window["node_id"].isin(event["nodes"])]
        event_alerts = event_nodes[
            (event_nodes["alert"] == 1)
            & (event_nodes["date"] >= start)
            & (event_nodes["date"] <= pd.Timestamp(event["end"]))
        ]
        corridor_first = event_alerts["date"].min() if not event_alerts.empty else pd.NaT
        corridor_pre = event_nodes[
            (event_nodes["alert"] == 1)
            & (event_nodes["date"] < start)
            & (event_nodes["date"] >= start - pd.Timedelta(days=30))
        ]
        corridor_pre_first = corridor_pre["date"].min() if not corridor_pre.empty else pd.NaT
        summaries.append(
            {
                "event_id": event["id"],
                "event_name": event["name"],
                "node_id": "__corridor__",
                "node_name": "Corridor (any event node)",
                "kind": "corridor",
                "event_start": start.date().isoformat(),
                "event_end": pd.Timestamp(event["end"]).date().isoformat(),
                "threshold": threshold,
                "threshold_rule": threshold_rule,
                "first_alert": corridor_first.date().isoformat()
                if pd.notna(corridor_first)
                else "",
                "first_pre_alert": corridor_pre_first.date().isoformat()
                if pd.notna(corridor_pre_first)
                else "",
                "pre_event_lead_days": (start - corridor_pre_first).days
                if pd.notna(corridor_pre_first)
                else np.nan,
                "detected": int(pd.notna(corridor_first)),
                "detection_latency_days": (corridor_first - start).days
                if pd.notna(corridor_first)
                else np.nan,
                "lead_days_start": (start - corridor_first).days
                if pd.notna(corridor_first)
                else np.nan,
                "trough_date": "",
                "lead_days_trough": np.nan,
                "alert_days_in_event": int(len(event_alerts)),
                "precision_in_event": float(event_alerts["label"].mean())
                if len(event_alerts)
                else np.nan,
                "max_prob_before_start": float(
                    event_nodes[event_nodes["date"] < start]["prob"].max()
                ),
                "max_prob_in_event": float(
                    event_nodes[
                        (event_nodes["date"] >= start)
                        & (event_nodes["date"] <= pd.Timestamp(event["end"]))
                    ]["prob"].max()
                ),
            }
        )

    summary_frame = pd.DataFrame(summaries)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary_frame.to_csv(output_dir / "event_backtest.csv", index=False)
    predictions.to_parquet(output_dir / "event_predictions.parquet", index=False)

    metadata = {
        "events": len(config["events"]),
        "detected_nodes": int(summary_frame[summary_frame["kind"] != "corridor"]["detected"].sum()),
        "event_nodes": int((summary_frame["kind"] != "corridor").sum()),
        "median_lead_days_trough": float(
            summary_frame[summary_frame["kind"] != "corridor"]["lead_days_trough"].median()
        ),
        "median_lead_days_start": float(
            summary_frame[summary_frame["kind"] != "corridor"]["lead_days_start"].median()
        ),
    }
    (output_dir / "event_metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary_frame, predictions, metadata
