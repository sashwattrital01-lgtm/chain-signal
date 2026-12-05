"""Run the prequential event backtest and print the replay summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from chainsignal.config import load_config, resolve_path  # noqa: E402
from chainsignal.eval.backtest import run_prequential_backtest  # noqa: E402
from chainsignal.eval.economics import run_economics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    processed = resolve_path(config, "processed_dir")
    reports = ROOT / "reports"

    features = pd.read_parquet(processed / "features.parquet")
    columns = json.loads(
        (processed / "feature_columns.json").read_text(encoding="utf-8")
    )
    summary, predictions, metadata = run_prequential_backtest(
        config, features, columns, output_dir=reports
    )
    test_predictions = pd.read_parquet(reports / "test_predictions.parquet")
    run_metadata = json.loads((reports / "run_metadata.json").read_text(encoding="utf-8"))
    economics = run_economics(
        config,
        test_predictions,
        summary,
        threshold=float(run_metadata["threshold"]),
        output_dir=reports,
    )
    print(json.dumps(metadata, indent=2))
    print(
        summary[
            [
                "event_id",
                "node_name",
                "detected",
                "first_alert",
                "detection_latency_days",
                "lead_days_trough",
                "alert_days_in_event",
                "max_prob_in_event",
            ]
        ].to_string(index=False)
    )
    print("\nEvent value (illustrative):")
    print(pd.read_csv(reports / "event_value.csv").to_string(index=False))
    print("\nThreshold frontier:")
    print(pd.read_csv(reports / "threshold_frontier.csv").to_string(index=False))
    print(f"\npredictions={len(predictions):,} -> {reports / 'event_predictions.parquet'}")
    print(f"economics net=${economics['event_net_value_usd']:,.0f}")


if __name__ == "__main__":
    main()
