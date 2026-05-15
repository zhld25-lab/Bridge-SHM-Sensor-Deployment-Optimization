"""Simulated sensor deployment data for bridge SHM optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import FEATURE_COLUMNS


def create_candidate_sensors(random_state: int = 42) -> pd.DataFrame:
    """Create 12 simulated candidate sensor locations along a bridge span."""
    rng = np.random.default_rng(random_state)
    sensor_ids = [f"sensor_{idx:02d}" for idx in range(1, 13)]
    x = np.linspace(0, 1100, len(sensor_ids))
    y = 18 * np.sin(np.pi * x / x.max())
    sensor_types = np.array(["accelerometer", "vibration_sensor"] * 6)
    base_cost = np.where(sensor_types == "accelerometer", 1250, 1050)
    location_factor = 1.0 + 0.12 * np.abs((x / x.max()) - 0.5)
    cost = np.round(base_cost * location_factor + rng.normal(0, 35, len(sensor_ids)), 2)
    reliability = np.round(rng.uniform(0.84, 0.98, len(sensor_ids)), 3)

    return pd.DataFrame(
        {
            "sensor_id": sensor_ids,
            "x": np.round(x, 3),
            "y": np.round(y, 3),
            "cost": cost,
            "reliability": reliability,
            "sensor_type": sensor_types,
        }
    )


def simulate_sensor_level_features(
    modal_df: pd.DataFrame,
    candidate_sensors: pd.DataFrame,
    output_csv_path: Path | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create sensor-level features from modal frequencies using location weights.

    These features are synthetic. They preserve the real modal-frequency samples
    but apply sensor-location weighting and controlled Gaussian noise.
    """
    rng = np.random.default_rng(random_state)
    base_features = modal_df[FEATURE_COLUMNS].reset_index(drop=True)
    feature_stds = base_features.std().replace(0, 1.0)
    bridge_length = candidate_sensors["x"].max()
    synthetic = pd.DataFrame(index=base_features.index)

    for _, sensor in candidate_sensors.iterrows():
        sensor_id = sensor["sensor_id"]
        location = sensor["x"] / bridge_length if bridge_length else 0.0
        reliability = float(sensor["reliability"])
        noise_scale = max(0.003, (1.0 - reliability) * 0.04)
        for mode_idx, feature in enumerate(FEATURE_COLUMNS, start=1):
            mode_shape_weight = (
                1.0
                + 0.20 * np.sin(mode_idx * np.pi * location)
                + 0.08 * np.cos((mode_idx + 1) * np.pi * location)
            )
            noise = rng.normal(0, feature_stds[feature] * noise_scale, len(base_features))
            synthetic[f"{sensor_id}_mode_{mode_idx}"] = (
                base_features[feature] * mode_shape_weight + noise
            )

    synthetic["label"] = modal_df["label"].values
    synthetic["label_binary"] = modal_df["label_binary"].values

    if output_csv_path is not None:
        output_csv_path = Path(output_csv_path)
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        synthetic.to_csv(output_csv_path, index=False)
    return synthetic

