"""Feature-engineering and label tests on synthetic series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chainsignal.features.build import _calendar_frame, _labels, _safe_ratio


def _series(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(values), freq="D"),
            "value": values,
        }
    )


def test_forward_label_fires_after_a_sustained_drop() -> None:
    values = [100.0] * 40 + [60.0] * 20
    labelled = _labels(
        _series(values),
        {
            "horizon_days": 7,
            "lookback_days": 28,
            "drop_threshold": 0.2,
            "min_level": 5,
        },
    )
    assert labelled["label"].iloc[36] == 1.0
    assert labelled["label"].iloc[20] == 0.0
    assert labelled["baseline28"].iloc[36] == pytest.approx(100.0)


def test_label_is_missing_without_forward_window() -> None:
    labelled = _labels(
        _series([100.0] * 60),
        {
            "horizon_days": 7,
            "lookback_days": 28,
            "drop_threshold": 0.2,
            "min_level": 5,
        },
    )
    assert labelled["label"].tail(7).isna().all()


def test_label_is_missing_below_minimum_level() -> None:
    labelled = _labels(
        _series([1.0] * 60),
        {
            "horizon_days": 7,
            "lookback_days": 28,
            "drop_threshold": 0.2,
            "min_level": 5,
        },
    )
    assert labelled["label"].isna().all()


def test_label_uses_only_past_baseline() -> None:
    values = [100.0] * 30 + [10.0] * 30
    labelled = _labels(
        _series(values),
        {
            "horizon_days": 7,
            "lookback_days": 28,
            "drop_threshold": 0.2,
            "min_level": 5,
        },
    )
    # The baseline on the first crash day still reflects the prior month.
    assert labelled["baseline28"].iloc[30] == pytest.approx(100.0)
    assert labelled["label"].iloc[24] == 1.0
    assert labelled["label"].iloc[23] == 0.0


def test_safe_ratio_avoids_division_by_zero() -> None:
    result = _safe_ratio(pd.Series([1.0, 2.0]), pd.Series([0.0, 2.0]))
    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx(1.0)


def test_calendar_frame_exposes_cyclical_terms() -> None:
    calendar = _calendar_frame(pd.date_range("2024-01-01", periods=10, freq="D"))
    assert {"doy_sin", "doy_cos", "is_cny_window", "is_golden_week"} <= set(calendar.columns)
    assert calendar["doy_sin"].between(-1, 1).all()
