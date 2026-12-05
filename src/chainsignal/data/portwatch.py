"""Download IMF PortWatch daily port, chokepoint, and disruption data."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from chainsignal.config import Node
from chainsignal.config import nodes as config_nodes

PORT_FIELDS = (
    "date,portid,portname,country,portcalls,portcalls_container,"
    "portcalls_cargo,import,export,import_container,export_container"
)
CHOKEPOINT_FIELDS = "date,portid,portname,n_total,n_cargo,n_container,n_tanker,capacity"


def _get_json(
    url: str,
    params: dict[str, Any],
    *,
    timeout: int = 120,
    retries: int = 5,
) -> dict[str, Any]:
    """GET JSON with retries for transient ArcGIS and network failures."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 429:
                time.sleep(min(5 * (attempt + 1), 60))
                continue
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and "error" in payload:
                raise RuntimeError(f"ArcGIS error: {payload['error']}")
            return payload
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"Failed after {retries} attempts: {last_error}")


def _layer_url(base: str, node: Node) -> str:
    layer = "Daily_Ports_Data" if node.kind == "port" else "Daily_Chokepoints_Data"
    return f"{base}/{layer}/FeatureServer/0/query"


def fetch_node(
    node: Node,
    *,
    base: str,
    start_date: str,
    end_date: str,
    page_size: int = 1000,
    timeout: int = 120,
    retries: int = 5,
) -> pd.DataFrame:
    """Fetch the full daily history for one node, paginating the ArcGIS layer."""
    fields = PORT_FIELDS if node.kind == "port" else CHOKEPOINT_FIELDS
    url = _layer_url(base, node)
    where = f"portid = '{node.id}' AND date >= '{start_date}' AND date <= '{end_date}'"
    frames: list[pd.DataFrame] = []
    offset = 0
    while True:
        payload = _get_json(
            url,
            {
                "where": where,
                "outFields": fields,
                "returnGeometry": "false",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "orderByFields": "date ASC",
                "f": "json",
            },
            timeout=timeout,
            retries=retries,
        )
        features = payload.get("features", [])
        if not features:
            break
        frames.append(pd.DataFrame([item["attributes"] for item in features]))
        if len(features) < page_size:
            break
        offset += page_size
        time.sleep(0.15)
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"])
    for column in frame.columns:
        if column not in {"date", "portid", "portname", "country"}:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.drop_duplicates(subset=["date"]).sort_values("date")
    frame["node_id"] = node.id
    frame["node_name"] = node.name
    frame["kind"] = node.kind
    frame["region"] = node.region
    frame["metric"] = node.metric
    return frame.reset_index(drop=True)


def download_nodes(
    config: dict[str, Any],
    *,
    raw_dir: Path,
    force: bool = False,
    workers: int = 4,
) -> pd.DataFrame:
    """Download all configured nodes, using per-node parquet caches."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    base = config["data"]["portwatch_base"]
    start = config["project"]["start_date"]
    end = config["project"]["end_date"]
    page_size = int(config["data"]["page_size"])
    timeout = int(config["data"]["timeout"])
    retries = int(config["data"]["retries"])
    node_list = config_nodes(config)

    def run(node: Node) -> tuple[str, int]:
        path = raw_dir / f"{node.id}.parquet"
        if path.exists() and not force:
            return node.id, len(pd.read_parquet(path))
        frame = fetch_node(
            node,
            base=base,
            start_date=start,
            end_date=end,
            page_size=page_size,
            timeout=timeout,
            retries=retries,
        )
        if frame.empty:
            raise RuntimeError(f"No rows returned for {node.id} ({node.name})")
        frame.to_parquet(path, index=False)
        return node.id, len(frame)

    results: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, node): node for node in node_list}
        for future in as_completed(futures):
            node = futures[future]
            try:
                results.append(future.result())
                print(f"  {node.id:<14} {node.name:<22} rows={results[-1][1]}")
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"  FAILED {node.id} {node.name}: {exc}")
                raise

    frames = [pd.read_parquet(raw_dir / f"{node.id}.parquet") for node in node_list]
    panel = pd.concat(frames, ignore_index=True)
    # The metric column differs by node kind, so resolve it row by row.
    panel["value"] = float("nan")
    port_mask = panel["kind"] == "port"
    panel.loc[port_mask, "value"] = pd.to_numeric(
        panel.loc[port_mask, "portcalls_container"], errors="coerce"
    )
    panel.loc[~port_mask, "value"] = pd.to_numeric(
        panel.loc[~port_mask, "n_container"], errors="coerce"
    )
    panel = panel.sort_values(["node_id", "date"]).reset_index(drop=True)
    panel.to_parquet(raw_dir.parent / "portwatch_panel.parquet", index=False)
    return panel


def fetch_ports_metadata(
    config: dict[str, Any], *, timeout: int = 120, retries: int = 5
) -> pd.DataFrame:
    """Fetch the PortWatch port master table."""
    base = config["data"]["portwatch_base"]
    url = f"{base}/PortWatch_ports_database/FeatureServer/0/query"
    frames: list[pd.DataFrame] = []
    offset = 0
    page_size = 1000
    while True:
        payload = _get_json(
            url,
            {
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "false",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "orderByFields": "portid ASC",
                "f": "json",
            },
            timeout=timeout,
            retries=retries,
        )
        features = payload.get("features", [])
        if not features:
            break
        frames.append(pd.DataFrame([item["attributes"] for item in features]))
        if len(features) < page_size:
            break
        offset += page_size
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["portid"])
    return frame.sort_values("portid").reset_index(drop=True)


def fetch_disruptions(
    config: dict[str, Any], *, timeout: int = 120, retries: int = 5
) -> pd.DataFrame:
    """Fetch the PortWatch natural-hazard disruption event table."""
    base = config["data"]["portwatch_base"]
    url = f"{base}/portwatch_disruptions_database/FeatureServer/0/query"
    payload = _get_json(
        url,
        {
            "where": "1=1",
            "outFields": (
                "eventid,eventtype,eventname,alertlevel,country,fromdate,todate,"
                "severitytext,affectedports,n_affectedports"
            ),
            "returnGeometry": "false",
            "resultRecordCount": 2000,
            "orderByFields": "fromdate ASC",
            "f": "json",
        },
        timeout=timeout,
        retries=retries,
    )
    frame = pd.DataFrame([item["attributes"] for item in payload.get("features", [])])
    if frame.empty:
        return frame
    for column in ("fromdate", "todate"):
        frame[column] = pd.to_datetime(frame[column], unit="ms", errors="coerce")
    frame["eventid"] = frame["eventid"].astype("int64")
    return frame.sort_values("fromdate").reset_index(drop=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_manifest(raw_dir: Path) -> dict[str, Any]:
    """Write checksums and row counts for every raw artefact."""
    manifest: dict[str, Any] = {"generated_at_utc": pd.Timestamp.utcnow().isoformat()}
    for path in sorted(raw_dir.rglob("*.parquet")):
        frame = pd.read_parquet(path)
        manifest[str(path.relative_to(raw_dir))] = {
            "rows": int(len(frame)),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    with (raw_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return manifest
