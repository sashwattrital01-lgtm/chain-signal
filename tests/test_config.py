"""Configuration and corridor-definition tests."""

from __future__ import annotations

from chainsignal.config import load_config, nodes, project_root, resolve_path


def test_default_config_loads() -> None:
    config = load_config()
    assert config["project"]["name"] == "ChainSignal"
    assert config["project"]["start_date"] == "2019-01-01"


def test_corridor_has_expected_nodes_and_unique_ids() -> None:
    corridor = nodes(load_config())
    ids = [node.id for node in corridor]
    assert len(corridor) == 31
    assert len(set(ids)) == 31
    assert sum(node.kind == "port" for node in corridor) == 21
    assert sum(node.kind == "chokepoint" for node in corridor) == 10


def test_every_route_reference_resolves() -> None:
    corridor = nodes(load_config())
    ids = {node.id for node in corridor}
    for node in corridor:
        assert set(node.route) <= ids
    assert all(node.route for node in corridor if node.kind == "port")


def test_splits_are_ordered() -> None:
    splits = load_config()["splits"]
    assert splits["train_end"] < splits["calib_end"] < splits["valid_end"] < splits["test_end"]


def test_paths_resolve_under_project_root() -> None:
    config = load_config()
    processed = resolve_path(config, "processed_dir")
    assert processed == project_root() / config["data"]["processed_dir"]
