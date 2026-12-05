"""Build the ChainSignal feature matrix from raw PortWatch and attention data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from chainsignal.config import load_config, resolve_path  # noqa: E402
from chainsignal.features.build import build_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = resolve_path(config, "raw_dir")
    processed_dir = resolve_path(config, "processed_dir")

    panel = pd.read_parquet(raw_dir / "portwatch_panel.parquet")
    pageviews = pd.read_parquet(raw_dir / "pageviews_panel.parquet")
    disruptions = pd.read_parquet(raw_dir / "disruptions.parquet")

    features, columns, graph = build_features(
        panel, pageviews, disruptions, config, output_dir=processed_dir
    )
    print(f"rows={len(features):,} nodes={features['node_id'].nunique()} features={len(columns)}")
    print(features.groupby("split")["label"].agg(["size", "mean"]).round(4).to_string())
    print("\nGraph hubs:")
    print(graph.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
