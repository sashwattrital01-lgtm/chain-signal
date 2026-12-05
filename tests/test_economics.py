"""Alert-episode and review-cost tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chainsignal.eval.economics import alert_episodes, episode_frame, threshold_sweep


def _predictions() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    frame = pd.DataFrame(
        {
            "node_id": "n1",
            "node_name": "Test node",
            "kind": "port",
            "region": "China",
            "date": dates,
            "prob": 0.0,
            "ratio_7": 1.0,
            "label": 0.0,
            "active_events": 0,
        }
    )
    frame.loc[frame["date"].isin(dates[[0, 1, 2, 10, 11, 30]]), "prob"] = 0.5
    frame.loc[frame["date"] == dates[1], "label"] = 1.0
    frame.loc[frame["date"] == dates[12], "label"] = 1.0
    frame.loc[frame["date"] == dates[38], "label"] = 1.0
    return frame


def test_episode_frame_collapses_alert_days_and_uses_forward_window() -> None:
    episodes = episode_frame(_predictions(), 0.125)
    assert len(episodes) == 3
    assert episodes["hit"].sum() == 2
    first = episodes.sort_values("start").iloc[0]
    assert first["days"] == 3
    # A label eight days after the third episode starts is outside its window.
    assert episodes.sort_values("start").iloc[2]["hit"] == 0


def test_alert_episodes_returns_counts_and_precision() -> None:
    episodes, hits, precision = alert_episodes(_predictions(), 0.125)
    assert (episodes, hits) == (3, 2)
    assert precision == pytest.approx(2 / 3)


def test_empty_alert_set_is_safe() -> None:
    episodes, hits, precision = alert_episodes(_predictions(), 0.99)
    assert (episodes, hits) == (0, 0)
    assert np.isnan(precision)


def test_threshold_sweep_prices_reviews() -> None:
    frame = _predictions()
    sweep = threshold_sweep(frame, [0.125, 0.9], alert_review_cost_usd=100.0)
    assert list(sweep["threshold"]) == [0.125, 0.9]
    assert sweep.loc[0, "review_cost_usd"] == 300.0
    assert sweep.loc[1, "episodes"] == 0
    assert sweep.loc[1, "review_cost_usd"] == 0.0
