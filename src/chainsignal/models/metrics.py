"""Classification metrics, calibration error, and operating-point selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Quantile-binned expected calibration error."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    frame["bin"] = pd.qcut(frame["p"], q=n_bins, duplicates="drop")
    grouped = frame.groupby("bin", observed=True).agg(
        n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean")
    )
    weights = grouped["n"] / grouped["n"].sum()
    return float((weights * (grouped["observed"] - grouped["predicted"]).abs()).sum())


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    *,
    probabilistic: bool = True,
) -> dict[str, float]:
    """Ranking, calibration, and threshold metrics at one operating point."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    alert = (y_prob >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, alert, average="binary", zero_division=0
    )
    prevalence = float(y_true.mean()) if len(y_true) else float("nan")
    top_n = max(1, int(0.10 * len(y_prob)))
    top = np.argsort(-y_prob)[:top_n]
    lift = float(y_true[top].mean() / prevalence) if prevalence else float("nan")
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": prevalence,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)) if probabilistic else np.nan,
        "ece": expected_calibration_error(y_true, y_prob) if probabilistic else np.nan,
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "alert_rate": float(alert.mean()),
        "alerts": int(alert.sum()),
        "lift_at_10pct": lift,
    }


def choose_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    target_precision: float = 0.50,
    min_alerts: int = 20,
) -> tuple[float, str]:
    """Pick the highest-recall threshold that clears a precision target.

    Falls back to the maximum-F1 threshold when the target is unreachable.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    precision = precision[:-1]
    recall = recall[:-1]
    eligible = precision >= target_precision
    if eligible.any():
        # Highest recall among thresholds that clear the precision floor.
        candidates = np.where(eligible)[0]
        best = candidates[np.argmax(recall[candidates])]
        threshold = float(np.clip(thresholds[best], 0.01, 0.99))
        return threshold, "precision_floor"
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1))
    threshold = float(np.clip(thresholds[best], 0.01, 0.99))
    return threshold, "max_f1"


def threshold_at_alert_rate(y_prob: np.ndarray, alert_rate: float) -> float:
    """Return the score cutoff that alerts on the top ``alert_rate`` share."""
    rate = float(np.clip(alert_rate, 0.0, 1.0))
    if rate <= 0:
        return 1.0
    return float(np.quantile(np.asarray(y_prob, dtype=float), 1.0 - rate))


def pr_curve_frame(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    return pd.DataFrame(
        {
            "precision": precision[:-1],
            "recall": recall[:-1],
            "threshold": thresholds,
        }
    )
