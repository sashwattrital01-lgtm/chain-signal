"""Train the ChainSignal alert model and write evaluation artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from chainsignal.config import load_config, resolve_path  # noqa: E402
from chainsignal.models.train import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    processed = resolve_path(config, "processed_dir")
    reports = ROOT / "reports"

    features = pd.read_parquet(processed / "features.parquet")
    columns = json.loads((processed / "feature_columns.json").read_text(encoding="utf-8"))
    metadata = run_training(config, features, columns, output_dir=reports)
    print(json.dumps(metadata, indent=2))

    metrics = pd.read_csv(reports / "model_metrics.csv")
    print(
        metrics[metrics["split"].isin(["policy", "test"])][
            [
                "model",
                "split",
                "pr_auc",
                "roc_auc",
                "brier",
                "precision",
                "recall",
                "f1",
                "alert_rate",
                "selected",
            ]
        ]
        .sort_values(["split", "pr_auc"], ascending=[True, False])
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
