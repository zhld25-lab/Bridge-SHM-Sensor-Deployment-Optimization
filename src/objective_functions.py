"""Objective functions for sensor subset optimization."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .topology_metrics import compute_topology_metrics


def repair_mask(mask, candidate_sensors: pd.DataFrame, fixed_k: int | None = None, max_cost: float | None = None, rng=None):
    """Repair a binary sensor-selection mask to satisfy simple constraints."""
    rng = rng or np.random.default_rng()
    repaired = np.asarray(mask).astype(int).copy()
    n_sensors = len(repaired)
    repaired = np.where(repaired > 0, 1, 0)

    if fixed_k is not None:
        fixed_k = int(np.clip(fixed_k, 1, n_sensors))
        selected = np.flatnonzero(repaired)
        if len(selected) > fixed_k:
            turn_off = rng.choice(selected, size=len(selected) - fixed_k, replace=False)
            repaired[turn_off] = 0
        elif len(selected) < fixed_k:
            available = np.flatnonzero(repaired == 0)
            turn_on = rng.choice(available, size=fixed_k - len(selected), replace=False)
            repaired[turn_on] = 1
    elif repaired.sum() == 0:
        repaired[rng.integers(0, n_sensors)] = 1

    if max_cost is not None:
        costs = candidate_sensors["cost"].to_numpy(float)
        while repaired.sum() > 1 and float(np.dot(repaired, costs)) > max_cost:
            selected = np.flatnonzero(repaired)
            probabilities = costs[selected] / costs[selected].sum()
            repaired[rng.choice(selected, p=probabilities)] = 0
    return repaired


@dataclass
class ObjectiveEvaluator:
    """Evaluate sensor subsets for detection performance and topology quality."""

    sensor_dataset: pd.DataFrame
    candidate_sensors: pd.DataFrame
    random_state: int = 42
    cv_splits: int = 3
    cache: dict = field(default_factory=dict)

    def selected_feature_columns(self, mask) -> list[str]:
        """Return synthetic sensor feature columns for selected sensors."""
        mask = np.asarray(mask).astype(bool)
        selected_ids = self.candidate_sensors.loc[mask, "sensor_id"].tolist()
        return [f"{sensor_id}_mode_{mode_idx}" for sensor_id in selected_ids for mode_idx in range(1, 5)]

    def _classifier_scores(self, feature_columns: list[str]) -> tuple[float, float]:
        """Train a balanced classifier with stratified CV and return macro-F1 and accuracy."""
        if not feature_columns:
            return 0.0, 0.0
        x = self.sensor_dataset[feature_columns]
        y = self.sensor_dataset["label_binary"].astype(int)
        min_class_count = int(y.value_counts().min())
        n_splits = max(2, min(self.cv_splits, min_class_count))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        f1_values = []
        accuracy_values = []
        for train_idx, test_idx in cv.split(x, y):
            model = Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )
            model.fit(x.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(x.iloc[test_idx])
            f1_values.append(f1_score(y.iloc[test_idx], pred, average="macro", zero_division=0))
            accuracy_values.append(accuracy_score(y.iloc[test_idx], pred))
        return float(np.mean(f1_values)), float(np.mean(accuracy_values))

    def evaluate(self, mask) -> dict:
        """Evaluate one binary sensor layout."""
        key = tuple(np.asarray(mask).astype(int).tolist())
        if key in self.cache:
            return self.cache[key].copy()

        feature_columns = self.selected_feature_columns(mask)
        macro_f1, accuracy = self._classifier_scores(feature_columns)
        topology = compute_topology_metrics(mask, self.candidate_sensors)
        result = {
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            **topology,
        }
        result["fitness"] = scalar_fitness(result)
        result["objective_vector"] = np.array(
            [
                result["macro_f1"],
                result["coverage_score"],
                result["connectivity_score"],
                -result["normalized_cost"],
                -result["sensor_count"] / len(self.candidate_sensors),
                -result["redundancy_penalty"],
            ],
            dtype=float,
        )
        self.cache[key] = result.copy()
        return result


def scalar_fitness(metrics: dict) -> float:
    """Single-objective fitness used by GA and PSO."""
    return float(
        0.45 * metrics.get("macro_f1", 0.0)
        + 0.20 * metrics.get("coverage_score", 0.0)
        + 0.15 * metrics.get("connectivity_score", 0.0)
        + 0.10 * metrics.get("reliability_score", 0.0)
        - 0.05 * metrics.get("normalized_cost", 0.0)
        - 0.05 * metrics.get("redundancy_penalty", 0.0)
    )

