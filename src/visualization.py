"""Plotting functions for bridge SHM and sensor optimization outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.plotting import scatter_matrix
from sklearn.metrics import ConfusionMatrixDisplay

from .data_loader import FEATURE_COLUMNS
from .topology_metrics import build_sensor_graph


def _save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_modal_frequency_distribution(df: pd.DataFrame, output_path: Path):
    """Plot modal frequency distributions by bridge condition."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.ravel()
    colors = {"undamaged": "#2f7ed8", "damaged": "#d9534f"}
    for ax, feature in zip(axes, FEATURE_COLUMNS):
        for label, group in df.groupby("label"):
            ax.hist(group[feature], bins=18, alpha=0.65, label=label, color=colors[label])
        ax.set_title(feature.replace("_", " ").title())
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Sample count")
        ax.grid(alpha=0.25)
    axes[0].legend()
    _save(fig, output_path)


def plot_modal_scatter_matrix(df: pd.DataFrame, output_path: Path):
    """Create a scatter-matrix alternative to a pairplot using matplotlib."""
    color_map = df["label"].map({"undamaged": "#2f7ed8", "damaged": "#d9534f"})
    axes = scatter_matrix(
        df[FEATURE_COLUMNS],
        figsize=(9, 9),
        diagonal="hist",
        c=color_map,
        alpha=0.75,
        marker="o",
    )
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    fig = axes[0, 0].figure
    _save(fig, output_path)


def plot_confusion_matrix(confusion, output_path: Path):
    """Save a labeled confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion,
        display_labels=["undamaged", "damaged"],
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Best Baseline Confusion Matrix")
    _save(fig, output_path)


def plot_sensor_network(candidate_sensors: pd.DataFrame, output_path: Path, selected_mask=None, title=None):
    """Plot all candidate sensors and optionally highlight a selected subset."""
    graph = build_sensor_graph(candidate_sensors)
    positions = {
        row["sensor_id"]: (float(row["x"]), float(row["y"]))
        for _, row in candidate_sensors.iterrows()
    }
    selected_ids = set()
    if selected_mask is not None:
        selected_ids = set(candidate_sensors.loc[np.asarray(selected_mask).astype(bool), "sensor_id"])

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for node_a, node_b, data in graph.edges(data=True):
        x_values = [positions[node_a][0], positions[node_b][0]]
        y_values = [positions[node_a][1], positions[node_b][1]]
        ax.plot(x_values, y_values, color="#a8b4c6", linewidth=1.1, alpha=0.75, zorder=1)

    all_colors = ["#e45756" if sensor_id in selected_ids else "#4c78a8" for sensor_id in candidate_sensors["sensor_id"]]
    sizes = [150 if sensor_id in selected_ids else 85 for sensor_id in candidate_sensors["sensor_id"]]
    ax.scatter(candidate_sensors["x"], candidate_sensors["y"], s=sizes, c=all_colors, edgecolor="white", linewidth=1.2, zorder=2)
    for _, row in candidate_sensors.iterrows():
        ax.text(row["x"], row["y"] + 4.2, row["sensor_id"].replace("sensor_", "S"), ha="center", fontsize=8)

    ax.plot(candidate_sensors["x"], candidate_sensors["y"], color="#444", linewidth=1.2, alpha=0.35)
    ax.set_title(title or "Simulated Candidate Sensor Network")
    ax.set_xlabel("Bridge span x-coordinate")
    ax.set_ylabel("Bridge deck y-coordinate")
    ax.grid(alpha=0.25)
    _save(fig, output_path)


def plot_convergence(history, output_path: Path, title: str):
    """Save an optimizer convergence curve."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(range(1, len(history) + 1), history, marker="o", linewidth=2, markersize=4, color="#2f7ed8")
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best fitness")
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_pareto_front(pareto_df: pd.DataFrame, output_path: Path):
    """Plot macro-F1 versus deployment cost for Pareto solutions."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    scatter = ax.scatter(
        pareto_df["deployment_cost"],
        pareto_df["macro_f1"],
        c=pareto_df["sensor_count"],
        cmap="viridis",
        s=75,
        edgecolor="white",
    )
    ax.set_title("MOGA Pareto Front")
    ax.set_xlabel("Deployment cost")
    ax.set_ylabel("Macro-F1")
    ax.grid(alpha=0.3)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Number of sensors")
    _save(fig, output_path)


def plot_optimization_comparison(comparison_df: pd.DataFrame, output_path: Path):
    """Compare macro-F1 and fitness across optimization approaches."""
    plot_df = comparison_df.copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(plot_df))
    width = 0.36
    ax.bar(x - width / 2, plot_df["macro_f1"], width, label="Macro-F1", color="#4c78a8")
    ax.bar(x + width / 2, plot_df["fitness"], width, label="Fitness", color="#f58518")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["method"], rotation=20, ha="right")
    ax.set_ylim(0, max(1.0, float(plot_df[["macro_f1", "fitness"]].max().max()) + 0.05))
    ax.set_title("Optimization Method Comparison")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save(fig, output_path)

