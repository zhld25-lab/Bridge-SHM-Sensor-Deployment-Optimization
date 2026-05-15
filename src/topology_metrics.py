"""Network topology metrics for simulated bridge sensor layouts."""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd


def build_sensor_graph(candidate_sensors: pd.DataFrame, distance_threshold: float = 180.0) -> nx.Graph:
    """Build a communication graph for sensors within a distance threshold."""
    graph = nx.Graph()
    for _, row in candidate_sensors.iterrows():
        graph.add_node(
            row["sensor_id"],
            x=float(row["x"]),
            y=float(row["y"]),
            cost=float(row["cost"]),
            reliability=float(row["reliability"]),
            sensor_type=row["sensor_type"],
        )

    for _, a in candidate_sensors.iterrows():
        for _, b in candidate_sensors.iterrows():
            if a["sensor_id"] >= b["sensor_id"]:
                continue
            distance = float(np.hypot(a["x"] - b["x"], a["y"] - b["y"]))
            if distance <= distance_threshold:
                graph.add_edge(a["sensor_id"], b["sensor_id"], weight=distance)
    return graph


def compute_topology_metrics(
    mask,
    candidate_sensors: pd.DataFrame,
    distance_threshold: float = 180.0,
) -> dict:
    """Compute coverage, connectivity, cost, reliability, and redundancy metrics."""
    mask = np.asarray(mask).astype(bool)
    selected = candidate_sensors.loc[mask].copy()
    total_cost = float(candidate_sensors["cost"].sum())
    bridge_length = float(candidate_sensors["x"].max() - candidate_sensors["x"].min())

    if selected.empty:
        return {
            "coverage_score": 0.0,
            "average_communication_distance": 0.0,
            "connectivity_score": 0.0,
            "redundancy_penalty": 1.0,
            "deployment_cost": 0.0,
            "normalized_cost": 0.0,
            "sensor_count": 0,
            "reliability_score": 0.0,
            "selected_sensors": "",
        }

    selected_positions = selected[["x", "y"]].to_numpy(float)
    all_positions = candidate_sensors[["x", "y"]].to_numpy(float)
    min_distances = np.min(
        np.linalg.norm(all_positions[:, None, :] - selected_positions[None, :, :], axis=2),
        axis=1,
    )
    proximity_coverage = float(np.mean(min_distances <= distance_threshold * 1.25))
    if len(selected) > 1 and bridge_length > 0:
        span_coverage = float((selected["x"].max() - selected["x"].min()) / bridge_length)
    else:
        span_coverage = 0.0
    coverage_score = float(np.clip(0.65 * proximity_coverage + 0.35 * span_coverage, 0, 1))

    graph = build_sensor_graph(selected, distance_threshold=distance_threshold)
    if len(selected) == 1:
        connectivity_score = 0.40
        avg_distance = 0.0
    else:
        components = list(nx.connected_components(graph))
        largest_component_ratio = max(len(component) for component in components) / len(selected)
        density = nx.density(graph) if len(selected) > 1 else 0.0
        connectivity_score = 1.0 if nx.is_connected(graph) else 0.75 * largest_component_ratio + 0.25 * density
        edge_distances = [data["weight"] for _, _, data in graph.edges(data=True)]
        avg_distance = float(np.mean(edge_distances)) if edge_distances else 0.0

    redundancy_distance = distance_threshold * 0.65
    pair_penalties = []
    for idx_a, idx_b in combinations(range(len(selected_positions)), 2):
        distance = float(np.linalg.norm(selected_positions[idx_a] - selected_positions[idx_b]))
        pair_penalties.append(max(0.0, 1.0 - distance / redundancy_distance))
    redundancy_penalty = float(np.mean(pair_penalties)) if pair_penalties else 0.0

    deployment_cost = float(selected["cost"].sum())
    return {
        "coverage_score": coverage_score,
        "average_communication_distance": avg_distance,
        "connectivity_score": float(np.clip(connectivity_score, 0, 1)),
        "redundancy_penalty": float(np.clip(redundancy_penalty, 0, 1)),
        "deployment_cost": deployment_cost,
        "normalized_cost": deployment_cost / total_cost if total_cost else 0.0,
        "sensor_count": int(len(selected)),
        "reliability_score": float(selected["reliability"].mean()),
        "selected_sensors": ", ".join(selected["sensor_id"].tolist()),
    }

