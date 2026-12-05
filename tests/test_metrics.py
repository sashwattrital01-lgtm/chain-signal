"""Metric, calibration, and threshold-selection tests."""

from __future__ import annotations

import numpy as np
import pytest

from chainsignal.models.metrics import (
    choose_threshold,
    classification_metrics,
    expected_calibration_error,
    pr_curve_frame,
    threshold_at_alert_rate,
)


def test_perfect_ranking_scores_one() -> None:
    metrics = classification_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["alerts"] == 2


def test_calibration_error_is_small_for_calibrated_scores() -> None:
    rng = np.random.default_rng(7)
    probabilities = rng.uniform(0.0, 1.0, 20_000)
    outcomes = rng.binomial(1, probabilities)
    assert expected_calibration_error(outcomes, probabilities) < 0.02


def test_threshold_selection_respects_precision_floor() -> None:
    y = np.array([0] * 10 + [1] * 10)
    p = np.concatenate([np.linspace(0.05, 0.45, 10), np.linspace(0.55, 0.95, 10)])
    threshold, reason = choose_threshold(y, p, target_precision=0.9)
    assert reason == "precision_floor"
    assert 0.4 <= threshold <= 0.5
    precision = y[p >= threshold].mean()
    assert precision >= 0.9


def test_alert_rate_cutoff_targets_the_tail() -> None:
    probabilities = np.linspace(0.0, 1.0, 101)
    cutoff = threshold_at_alert_rate(probabilities, 0.2)
    assert cutoff == pytest.approx(0.8, abs=1e-9)
    assert threshold_at_alert_rate(probabilities, 0.0) == 1.0


def test_pr_curve_frame_is_aligned() -> None:
    frame = pr_curve_frame(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.4, 0.6]))
    assert list(frame.columns) == ["precision", "recall", "threshold"]
    assert len(frame) == 4
