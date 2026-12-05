"""Download PortWatch and Wikimedia data for ChainSignal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chainsignal.config import load_config, resolve_path  # noqa: E402
from chainsignal.data.attention import download_pageviews  # noqa: E402
from chainsignal.data.portwatch import (  # noqa: E402
    download_nodes,
    fetch_disruptions,
    fetch_ports_metadata,
    write_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to base.yaml")
    parser.add_argument("--force", action="store_true", help="Ignore caches")
    parser.add_argument(
        "--skip-pageviews", action="store_true", help="Skip Wikimedia download"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = resolve_path(config, "raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("PortWatch daily nodes")
    panel = download_nodes(config, raw_dir=raw_dir / "portwatch", force=args.force)
    print(f"  panel rows={len(panel):,} nodes={panel['node_id'].nunique()}")

    print("PortWatch port master")
    ports = fetch_ports_metadata(config)
    ports.to_parquet(raw_dir / "ports_metadata.parquet", index=False)
    print(f"  ports={len(ports):,}")

    print("PortWatch disruptions")
    disruptions = fetch_disruptions(config)
    disruptions.to_parquet(raw_dir / "disruptions.parquet", index=False)
    print(f"  events={len(disruptions):,}")

    if not args.skip_pageviews:
        print("Wikimedia pageviews")
        pageviews = download_pageviews(config, raw_dir=raw_dir, force=args.force)
        print(f"  pageview rows={len(pageviews):,}")

    manifest = write_manifest(raw_dir)
    print(f"Manifest written with {len(manifest) - 1} artefacts")


if __name__ == "__main__":
    main()
