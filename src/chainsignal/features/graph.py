"""Corridor graph construction and cross-node risk propagation."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from chainsignal.config import Node


def build_route_graph(nodes: list[Node]) -> nx.Graph:
    """Build the port-chokepoint incidence graph plus sequential route edges."""
    graph = nx.Graph()
    for node in nodes:
        graph.add_node(node.id, kind=node.kind, name=node.name)
    for node in nodes:
        if node.kind != "port":
            continue
        previous: str | None = None
        for chokepoint in node.route:
            graph.add_edge(node.id, chokepoint, kind="route")
            if previous is not None:
                graph.add_edge(previous, chokepoint, kind="sequence")
            previous = chokepoint
    return graph


def graph_metrics(nodes: list[Node]) -> pd.DataFrame:
    """Return degree, betweenness, and dependency counts for every node."""
    graph = build_route_graph(nodes)
    betweenness = nx.betweenness_centrality(graph, normalized=True)
    rows: list[dict[str, object]] = []
    for node in nodes:
        dependent = [port.id for port in nodes if port.kind == "port" and node.id in port.route]
        rows.append(
            {
                "node_id": node.id,
                "node_degree": int(graph.degree(node.id)),
                "node_betweenness": float(betweenness.get(node.id, 0.0)),
                "dependent_ports": len(dependent),
                "route_length": len(node.route),
            }
        )
    return (
        pd.DataFrame(rows).sort_values("node_betweenness", ascending=False).reset_index(drop=True)
    )


def route_risk_features(features: pd.DataFrame, nodes: list[Node]) -> pd.DataFrame:
    """Propagate same-day and lagged chokepoint stress to ports and back.

    All inputs at date t are computed from data through t, so the resulting
    features are safe for a t+1..t+h prediction target.
    """
    z = features.pivot(index="date", columns="node_id", values="z_7").sort_index()
    ratio = features.pivot(index="date", columns="node_id", values="ratio_7").sort_index()

    global_frame = pd.DataFrame(index=z.index)
    global_frame["corridor_z_mean"] = z.mean(axis=1)
    global_frame["corridor_stress_count"] = (ratio < 0.85).sum(axis=1)
    global_frame["cape_ratio"] = ratio.get("chokepoint7", 1.0)
    global_frame["suez_ratio"] = ratio.get("chokepoint1", 1.0)
    global_frame["bab_ratio"] = ratio.get("chokepoint4", 1.0)
    global_frame["cape_minus_suez"] = global_frame["cape_ratio"] - global_frame["suez_ratio"]

    rows: list[pd.DataFrame] = []
    for node in nodes:
        frame = pd.DataFrame(index=z.index)
        if node.kind == "port":
            route = [item for item in node.route if item in z.columns]
            if route:
                max_risk = z[route].max(axis=1)
                frame["route_risk_max"] = max_risk
                frame["route_risk_mean"] = z[route].mean(axis=1)
                frame["route_risk_min"] = z[route].min(axis=1)
                frame["route_risk_max_lag7"] = max_risk.shift(7)
                frame["route_risk_max_lag14"] = max_risk.shift(14)
                frame["route_risk_trend"] = max_risk - max_risk.shift(7)
            else:
                for column in (
                    "route_risk_max",
                    "route_risk_mean",
                    "route_risk_min",
                    "route_risk_max_lag7",
                    "route_risk_max_lag14",
                    "route_risk_trend",
                ):
                    frame[column] = 0.0
            for column in (
                "dependent_ratio_mean",
                "dependent_ratio_min",
                "dependent_stress_count",
            ):
                frame[column] = 0.0
        else:
            dependent = [port.id for port in nodes if port.kind == "port" and node.id in port.route]
            if dependent:
                frame["dependent_ratio_mean"] = ratio[dependent].mean(axis=1)
                frame["dependent_ratio_min"] = ratio[dependent].min(axis=1)
                frame["dependent_stress_count"] = (ratio[dependent] < 0.85).sum(axis=1)
            else:
                frame["dependent_ratio_mean"] = 1.0
                frame["dependent_ratio_min"] = 1.0
                frame["dependent_stress_count"] = 0.0
            for column in (
                "route_risk_max",
                "route_risk_mean",
                "route_risk_min",
                "route_risk_max_lag7",
                "route_risk_max_lag14",
                "route_risk_trend",
            ):
                frame[column] = 0.0
        frame = frame.join(global_frame)
        frame["node_id"] = node.id
        rows.append(frame.reset_index())

    result = pd.concat(rows, ignore_index=True)
    numeric = [column for column in result.columns if column not in {"date", "node_id"}]
    result[numeric] = result[numeric].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result
