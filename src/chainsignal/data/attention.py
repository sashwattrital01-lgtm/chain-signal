"""Download public-attention signals from Wikimedia pageviews.

GDELT's DOC API was evaluated first but rate-limited this environment at the IP
level (HTTP 429 on every request). Wikimedia pageviews provide a reproducible,
key-free daily attention series for the same corridor entities. It is a salience
proxy, not a sentiment score; the limitation is documented in the data card.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

from chainsignal.config import nodes as config_nodes

USER_AGENT = "ChainSignal/0.1 (research portfolio; contact: local)"


def _month_start(value: str) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d") + "00"


def fetch_pageviews(
    article: str,
    *,
    start_date: str,
    end_date: str,
    timeout: int = 90,
    retries: int = 5,
) -> pd.DataFrame:
    """Fetch daily pageviews for one English Wikipedia article."""
    encoded = quote(article, safe="")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{encoded}/daily/"
        f"{_month_start(start_date)}/{_month_start(end_date)}"
    )
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            if response.status_code == 404:
                return pd.DataFrame(columns=["date", "views", "article"])
            if response.status_code == 429:
                time.sleep(min(10 * (attempt + 1), 60))
                continue
            response.raise_for_status()
            items = response.json().get("items", [])
            frame = pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        [item["timestamp"][:8] for item in items], format="%Y%m%d"
                    ),
                    "views": [int(item["views"]) for item in items],
                }
            )
            frame["article"] = article
            return frame
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            time.sleep(min(3**attempt, 30))
    raise RuntimeError(f"Pageviews failed for {article}: {last_error}")


def download_pageviews(
    config: dict[str, Any], *, raw_dir: Path, force: bool = False
) -> pd.DataFrame:
    """Download pageviews for every node article and return a long panel."""
    out_dir = raw_dir / "pageviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    start = config["project"]["start_date"]
    end = config["project"]["end_date"]
    frames: list[pd.DataFrame] = []
    for node in config_nodes(config):
        if not node.article:
            continue
        path = out_dir / f"{node.article}.parquet"
        if path.exists() and not force:
            frame = pd.read_parquet(path)
        else:
            frame = fetch_pageviews(node.article, start_date=start, end_date=end)
            if frame.empty:
                print(f"  pageviews MISSING {node.article}")
                continue
            frame.to_parquet(path, index=False)
        frame["node_id"] = node.id
        frames.append(frame)
        print(f"  pageviews {node.article:<32} rows={len(frame)}")
    if not frames:
        return pd.DataFrame(columns=["date", "views", "article", "node_id"])
    panel = pd.concat(frames, ignore_index=True)
    panel.to_parquet(raw_dir / "pageviews_panel.parquet", index=False)
    return panel
