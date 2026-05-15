"""Binary Particle Swarm Optimization for sensor subset selection."""

from __future__ import annotations

import numpy as np

from .objective_functions import repair_mask


class BinaryParticleSwarmOptimizer:
    """Binary PSO using sigmoid probability conversion."""

    def __init__(
        self,
        evaluator,
        n_sensors: int,
        swarm_size: int = 28,
        iterations: int = 24,
        inertia: float = 0.72,
        cognitive: float = 1.45,
        social: float = 1.45,
        fixed_k: int | None = None,
        max_cost: float | None = None,
        random_state: int = 42,
    ):
        self.evaluator = evaluator
        self.n_sensors = n_sensors
        self.swarm_size = swarm_size
        self.iterations = iterations
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social
        self.fixed_k = fixed_k
        self.max_cost = max_cost
        self.rng = np.random.default_rng(random_state)

    @staticmethod
    def _sigmoid(values):
        return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))

    def _random_position(self):
        if self.fixed_k is not None:
            position = np.zeros(self.n_sensors, dtype=int)
            position[self.rng.choice(self.n_sensors, size=self.fixed_k, replace=False)] = 1
        else:
            position = self.rng.integers(0, 2, size=self.n_sensors)
        return repair_mask(position, self.evaluator.candidate_sensors, self.fixed_k, self.max_cost, self.rng)

    def run(self):
        """Run binary PSO and return the best mask, metrics, and convergence history."""
        positions = np.array([self._random_position() for _ in range(self.swarm_size)])
        velocities = self.rng.normal(0, 1, size=(self.swarm_size, self.n_sensors))
        personal_best_positions = positions.copy()
        personal_best_scores = np.array([self.evaluator.evaluate(pos)["fitness"] for pos in positions])
        global_best_idx = int(np.argmax(personal_best_scores))
        global_best_position = personal_best_positions[global_best_idx].copy()
        global_best_metrics = self.evaluator.evaluate(global_best_position).copy()
        history = []

        for _ in range(self.iterations):
            r1 = self.rng.random((self.swarm_size, self.n_sensors))
            r2 = self.rng.random((self.swarm_size, self.n_sensors))
            velocities = (
                self.inertia * velocities
                + self.cognitive * r1 * (personal_best_positions - positions)
                + self.social * r2 * (global_best_position - positions)
            )
            probabilities = self._sigmoid(velocities)
            positions = (self.rng.random((self.swarm_size, self.n_sensors)) < probabilities).astype(int)
            positions = np.array(
                [
                    repair_mask(pos, self.evaluator.candidate_sensors, self.fixed_k, self.max_cost, self.rng)
                    for pos in positions
                ]
            )

            for idx, position in enumerate(positions):
                metrics = self.evaluator.evaluate(position)
                if metrics["fitness"] > personal_best_scores[idx]:
                    personal_best_scores[idx] = metrics["fitness"]
                    personal_best_positions[idx] = position.copy()
                    if metrics["fitness"] > global_best_metrics["fitness"]:
                        global_best_position = position.copy()
                        global_best_metrics = metrics.copy()
            history.append(global_best_metrics["fitness"])

        return {
            "best_mask": global_best_position,
            "best_metrics": global_best_metrics,
            "history": history,
        }

