"""Configuration loading for ChainSignal."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Node:
    """A port or chokepoint on the corridor."""

    id: str
    name: str
    kind: str
    country: str
    region: str
    metric: str
    article: str
    route: tuple[str, ...]
    lat: float = 0.0
    lon: float = 0.0


def project_root() -> Path:
    """Return the repository root (the folder that contains ``configs/``)."""
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config, resolving the default relative to the repo root."""
    if path is None:
        path = project_root() / "configs" / "base.yaml"
    path = Path(path)
    if not path.is_absolute():
        path = project_root() / path
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {path} did not parse to a mapping")
    return config


def _coordinates() -> dict[str, tuple[float, float]]:
    path = project_root() / "configs" / "node_coordinates.csv"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            row["node_id"]: (float(row["lat"]), float(row["lon"])) for row in csv.DictReader(handle)
        }


def nodes(config: dict[str, Any]) -> list[Node]:
    """Return typed node definitions from a loaded config."""
    coordinates = _coordinates()
    result: list[Node] = []
    for raw in config.get("nodes", []):
        node_id = str(raw["id"])
        lat, lon = coordinates.get(node_id, (0.0, 0.0))
        result.append(
            Node(
                id=node_id,
                name=str(raw["name"]),
                kind=str(raw["kind"]),
                country=str(raw.get("country", "")),
                region=str(raw.get("region", "")),
                metric=str(raw["metric"]),
                article=str(raw.get("article", "")),
                route=tuple(str(item) for item in raw.get("route", [])),
                lat=float(raw.get("lat", lat)),
                lon=float(raw.get("lon", lon)),
            )
        )
    if not result:
        raise ValueError("Config contains no nodes")
    return result


def resolve_path(config: dict[str, Any], key: str, *, base: Path | None = None) -> Path:
    """Resolve a path from the config relative to the repository root."""
    base = base or project_root()
    value = config["data"][key]
    path = Path(value)
    return path if path.is_absolute() else base / path
