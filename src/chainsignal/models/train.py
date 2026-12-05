"""Train, calibrate, select, and persist the ChainSignal alert model."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from chainsignal.models.metrics import (
    choose_threshold,
    classification_metrics,
    pr_curve_frame,
)

ATTENTION_FEATURES = ("log_views", "attention_z_7", "attention_spike", "attention_trend")
GRAPH_FEATURES = (
    "route_risk_max",
    "route_risk_mean",
    "route_risk_min",
    "route_risk_max_lag7",
    "route_risk_max_lag14",
    "route_risk_trend",
    "dependent_ratio_mean",
    "dependent_ratio_min",
    "dependent_stress_count",
    "corridor_z_mean",
    "corridor_stress_count",
    "cape_ratio",
    "suez_ratio",
    "bab_ratio",
    "cape_minus_suez",
    "node_degree",
    "node_betweenness",
    "dependent_ports",
    "route_length",
)
EVENT_FEATURES = ("active_events", "events_last_7d", "max_alert_rank")


@dataclass
class ModelBundle:
    """A fitted model plus its calibration map and operating threshold."""

    name: str
    model: Any
    calibrator: Any | None
    feature_columns: list[str]
    threshold: float = 0.5
    threshold_rule: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(frame[self.feature_columns])[:, 1]
        if self.calibrator is not None:
            raw = self.calibrator.predict(raw)
        raw = np.clip(raw, 1e-6, 1 - 1e-6)
        return np.column_stack([1 - raw, raw])

    def predict_score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(frame)[:, 1]


def _gbm(config: dict[str, Any], *, balanced: bool) -> HistGradientBoostingClassifier:
    params = config["model"]
    return HistGradientBoostingClassifier(
        max_iter=int(params["max_iter"]),
        learning_rate=float(params["learning_rate"]),
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        l2_regularization=float(params["l2_regularization"]),
        class_weight="balanced" if balanced else None,
        early_stopping=False,
        random_state=int(params["random_state"]),
    )


def _logistic(config: dict[str, Any]) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=int(config["model"]["random_state"]),
                ),
            ),
        ]
    )


def _fit_calibrator(model: Any, frame: pd.DataFrame, columns: list[str]) -> Any:
    from sklearn.isotonic import IsotonicRegression

    raw = model.predict_proba(frame[columns])[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw, frame["label"].astype(int))
    return calibrator


def fit_bundle(
    name: str,
    model: Any,
    train: pd.DataFrame,
    calib: pd.DataFrame,
    columns: list[str],
) -> ModelBundle:
    model.fit(train[columns], train["label"].astype(int))
    calibrator = _fit_calibrator(model, calib, columns)
    return ModelBundle(
        name=name,
        model=model,
        calibrator=calibrator,
        feature_columns=columns,
    )


def _select_columns(columns: list[str], drop: tuple[str, ...]) -> list[str]:
    return [column for column in columns if column not in drop]


def _evaluate(
    bundle: ModelBundle, frame: pd.DataFrame, split: str
) -> tuple[dict[str, Any], pd.DataFrame]:
    scored = frame.copy()
    scored["prob"] = bundle.predict_score(scored)
    metrics = classification_metrics(
        scored["label"].astype(int).to_numpy(),
        scored["prob"].to_numpy(),
        bundle.threshold,
    )
    metrics.update({"model": bundle.name, "split": split, "selected": 0})
    return metrics, scored


def _rule_predictions(frame: pd.DataFrame) -> np.ndarray:
    # A transparent operations baseline: rank by how far the 7-day mean sits
    # below its 28-day median, in robust standard deviations.
    return np.clip(-frame["z_7"].to_numpy(dtype=float), -8, 8)


def run_training(
    config: dict[str, Any],
    features: pd.DataFrame,
    feature_columns: list[str],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Fit candidates, select a champion, and write model artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train = features[(features["split"] == "train") & features["label"].notna()].copy()
    calib = features[(features["split"] == "calib") & features["label"].notna()].copy()
    policy = features[(features["split"] == "policy") & features["label"].notna()].copy()
    test = features[(features["split"] == "test") & features["label"].notna()].copy()
    if min(len(train), len(calib), len(policy), len(test)) == 0:
        raise ValueError("One of train/calib/policy/test is empty")

    core_columns = _select_columns(
        feature_columns, ATTENTION_FEATURES + GRAPH_FEATURES + EVENT_FEATURES
    )
    no_attention = _select_columns(feature_columns, ATTENTION_FEATURES)
    no_graph = _select_columns(feature_columns, GRAPH_FEATURES)

    specs: list[tuple[str, Any, list[str], bool]] = [
        ("Logistic regression", _logistic(config), feature_columns, True),
        ("Gradient boosting", _gbm(config, balanced=False), feature_columns, True),
        (
            "Gradient boosting (balanced)",
            _gbm(config, balanced=True),
            feature_columns,
            True,
        ),
        ("Ablation: core only", _gbm(config, balanced=False), core_columns, False),
        (
            "Ablation: no attention",
            _gbm(config, balanced=False),
            no_attention,
            False,
        ),
        ("Ablation: no graph", _gbm(config, balanced=False), no_graph, False),
    ]

    metrics_rows: list[dict[str, Any]] = []
    bundles: dict[str, ModelBundle] = {}
    scored_frames: dict[str, pd.DataFrame] = {}
    for name, model, columns, candidate in specs:
        bundle = fit_bundle(name, model, train, calib, columns)
        bundle.metadata["candidate"] = candidate
        bundles[name] = bundle
        for split_name, frame in (
            ("calib", calib),
            ("policy", policy),
            ("test", test),
        ):
            metrics, scored = _evaluate(bundle, frame, split_name)
            metrics_rows.append(metrics)
            if split_name == "policy":
                scored_frames[name] = scored

    # Transparent rule baseline: ranking metrics only.
    rule_policy = policy.copy()
    rule_policy["prob"] = _rule_predictions(rule_policy)
    rule_threshold, rule_rule = choose_threshold(
        rule_policy["label"].astype(int).to_numpy(),
        rule_policy["prob"].to_numpy(),
        target_precision=0.50,
    )
    rule_metrics = classification_metrics(
        rule_policy["label"].astype(int).to_numpy(),
        rule_policy["prob"].to_numpy(),
        rule_threshold,
        probabilistic=False,
    )
    rule_metrics.update(
        {
            "model": "Rule: -z7",
            "split": "policy",
            "selected": 0,
            "threshold_rule": rule_rule,
        }
    )
    metrics_rows.append(rule_metrics)

    # Champion selection uses the policy half only, never the test set.
    candidates = [
        row
        for row in metrics_rows
        if row["split"] == "policy"
        and row["model"]
        in {
            "Logistic regression",
            "Gradient boosting",
            "Gradient boosting (balanced)",
        }
    ]
    champion_row = max(
        candidates,
        key=lambda row: (row["pr_auc"], -row["brier"] if not np.isnan(row["brier"]) else -1),
    )
    champion_name = champion_row["model"]
    champion = bundles[champion_name]

    policy_scored = scored_frames[champion_name]
    threshold, threshold_rule = choose_threshold(
        policy_scored["label"].astype(int).to_numpy(),
        policy_scored["prob"].to_numpy(),
        target_precision=0.50,
    )
    champion.threshold = threshold
    champion.threshold_rule = threshold_rule

    # Re-score the policy and test sets at the selected threshold.
    final_rows: list[dict[str, Any]] = []
    final_scored: dict[str, pd.DataFrame] = {}
    for split_name, frame in (("calib", calib), ("policy", policy), ("test", test)):
        metrics, scored = _evaluate(champion, frame, split_name)
        metrics["threshold_rule"] = threshold_rule
        metrics["selected"] = 1 if split_name == "test" else 0
        final_rows.append(metrics)
        final_scored[split_name] = scored
    metrics_rows = [
        row
        for row in metrics_rows
        if not (row["model"] == champion_name and row["split"] in {"calib", "policy", "test"})
    ] + final_rows
    for row in metrics_rows:
        if row["model"] == champion_name:
            row["selected"] = 1 if row["split"] == "test" else 0

    metrics_frame = pd.DataFrame(metrics_rows)
    ordered = [
        "model",
        "split",
        "selected",
        "n",
        "positives",
        "prevalence",
        "roc_auc",
        "pr_auc",
        "brier",
        "ece",
        "threshold",
        "threshold_rule",
        "precision",
        "recall",
        "f1",
        "alert_rate",
        "alerts",
        "lift_at_10pct",
    ]
    metrics_frame = metrics_frame.reindex(columns=ordered)
    metrics_frame.to_csv(output_dir / "model_metrics.csv", index=False)

    test_scored = final_scored["test"].copy()
    keep = [
        "date",
        "node_id",
        "node_name",
        "kind",
        "region",
        "value",
        "label",
        "severity",
        "prob",
        "ratio_7",
        "z_7",
        "route_risk_max",
        "attention_z_7",
        "active_events",
        "max_alert_rank",
    ]
    test_scored["alert"] = (test_scored["prob"] >= threshold).astype(int)
    test_scored[keep + ["alert"]].to_parquet(output_dir / "test_predictions.parquet", index=False)

    policy_out = final_scored["policy"].copy()
    policy_out["alert"] = (policy_out["prob"] >= threshold).astype(int)
    policy_out[keep + ["alert"]].to_parquet(output_dir / "policy_predictions.parquet", index=False)

    curve = pr_curve_frame(
        test_scored["label"].astype(int).to_numpy(), test_scored["prob"].to_numpy()
    )
    curve.to_csv(output_dir / "pr_curve.csv", index=False)

    # Permutation importance on a fixed test sample, raw model (pre-calibration).
    sample = test.sample(n=min(12000, len(test)), random_state=42)
    importance = permutation_importance(
        champion.model,
        sample[champion.feature_columns],
        sample["label"].astype(int),
        scoring="average_precision",
        n_repeats=3,
        random_state=42,
        max_samples=0.6,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": champion.feature_columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_frame.to_csv(output_dir / "feature_importance.csv", index=False)

    joblib.dump(
        {
            "name": champion.name,
            "model": champion.model,
            "calibrator": champion.calibrator,
            "feature_columns": champion.feature_columns,
            "threshold": champion.threshold,
            "threshold_rule": champion.threshold_rule,
        },
        output_dir / "model.joblib",
    )

    metadata = {
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "train_rows": int(len(train)),
        "calib_rows": int(len(calib)),
        "policy_rows": int(len(policy)),
        "test_rows": int(len(test)),
        "train_positives": int(train["label"].sum()),
        "test_positives": int(test["label"].sum()),
        "champion": champion.name,
        "threshold": champion.threshold,
        "threshold_rule": champion.threshold_rule,
        "policy_pr_auc": float(
            metrics_frame[
                (metrics_frame["model"] == champion.name) & (metrics_frame["split"] == "policy")
            ]["pr_auc"].iloc[0]
        ),
        "test_pr_auc": float(
            metrics_frame[
                (metrics_frame["model"] == champion.name) & (metrics_frame["split"] == "test")
            ]["pr_auc"].iloc[0]
        ),
        "test_precision": float(
            metrics_frame[
                (metrics_frame["model"] == champion.name) & (metrics_frame["split"] == "test")
            ]["precision"].iloc[0]
        ),
        "test_recall": float(
            metrics_frame[
                (metrics_frame["model"] == champion.name) & (metrics_frame["split"] == "test")
            ]["recall"].iloc[0]
        ),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
