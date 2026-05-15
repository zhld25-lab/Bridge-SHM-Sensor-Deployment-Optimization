"""Simplified NSGA-II style multi-objective GA."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .objective_functions import repair_mask


def dominates(vector_a: np.ndarray, vector_b: np.ndarray) -> bool:
    """Return True when vector_a Pareto-dominates vector_b for maximization."""
    return bool(np.all(vector_a >= vector_b) and np.any(vector_a > vector_b))


def non_dominated_sort(vectors: list[np.ndarray]) -> list[list[int]]:
    """Sort objective vectors into non-dominated fronts."""
    n_items = len(vectors)
    dominates_items = [set() for _ in range(n_items)]
    domination_counts = np.zeros(n_items, dtype=int)
    fronts = [[]]

    for i in range(n_items):
        for j in range(n_items):
            if i == j:
                continue
            if dominates(vectors[i], vectors[j]):
                dominates_items[i].add(j)
            elif dominates(vectors[j], vectors[i]):
                domination_counts[i] += 1
        if domination_counts[i] == 0:
            fronts[0].append(i)

    current = 0
    while fronts[current]:
        next_front = []
        for i in fronts[current]:
            for j in dominates_items[i]:
                domination_counts[j] -= 1
                if domination_counts[j] == 0:
                    next_front.append(j)
        current += 1
        fronts.append(next_front)
    return fronts[:-1]


def crowding_distance(front: list[int], vectors: list[np.ndarray]) -> dict[int, float]:
    """Compute NSGA-II crowding distance for a front."""
    distances = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            distances[idx] = np.inf
        return distances

    objectives = np.array([vectors[idx] for idx in front])
    n_objectives = objectives.shape[1]
    for objective_idx in range(n_objectives):
        order = np.argsort(objectives[:, objective_idx])
        sorted_front = [front[idx] for idx in order]
        distances[sorted_front[0]] = np.inf
        distances[sorted_front[-1]] = np.inf
        min_value = objectives[order[0], objective_idx]
        max_value = objectives[order[-1], objective_idx]
        if np.isclose(max_value, min_value):
            continue
        for pos in range(1, len(sorted_front) - 1):
            prev_value = objectives[order[pos - 1], objective_idx]
            next_value = objectives[order[pos + 1], objective_idx]
            distances[sorted_front[pos]] += (next_value - prev_value) / (max_value - min_value)
    return distances


class MultiObjectiveGeneticAlgorithm:
    """Simplified NSGA-II optimizer for sensor deployment trade-offs."""

    def __init__(
        self,
        evaluator,
        n_sensors: int,
        population_size: int = 36,
        generations: int = 28,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.08,
        fixed_k: int | None = None,
        max_cost: float | None = None,
        random_state: int = 42,
    ):
        self.evaluator = evaluator
        self.n_sensors = n_sensors
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.fixed_k = fixed_k
        self.max_cost = max_cost
        self.rng = np.random.default_rng(random_state)

    def _random_mask(self):
        if self.fixed_k is not None:
            mask = np.zeros(self.n_sensors, dtype=int)
            mask[self.rng.choice(self.n_sensors, size=self.fixed_k, replace=False)] = 1
        else:
            mask = self.rng.integers(0, 2, size=self.n_sensors)
        return repair_mask(mask, self.evaluator.candidate_sensors, self.fixed_k, self.max_cost, self.rng)

    def _crossover(self, parent_a, parent_b):
        if self.rng.random() > self.crossover_rate:
            return parent_a.copy(), parent_b.copy()
        point = self.rng.integers(1, self.n_sensors)
        return (
            np.concatenate([parent_a[:point], parent_b[point:]]),
            np.concatenate([parent_b[:point], parent_a[point:]]),
        )

    def _mutate(self, mask):
        mutated = mask.copy()
        flags = self.rng.random(self.n_sensors) < self.mutation_rate
        mutated[flags] = 1 - mutated[flags]
        return repair_mask(mutated, self.evaluator.candidate_sensors, self.fixed_k, self.max_cost, self.rng)

    def _rank_and_crowding(self, population):
        metrics = [self.evaluator.evaluate(mask) for mask in population]
        vectors = [item["objective_vector"] for item in metrics]
        fronts = non_dominated_sort(vectors)
        rank = {}
        crowding = {}
        for front_rank, front in enumerate(fronts):
            distances = crowding_distance(front, vectors)
            for idx in front:
                rank[idx] = front_rank
                crowding[idx] = distances[idx]
        return metrics, fronts, rank, crowding

    def _tournament_select(self, population, rank, crowding):
        a, b = self.rng.choice(len(population), size=2, replace=False)
        if rank[a] < rank[b]:
            return population[a].copy()
        if rank[b] < rank[a]:
            return population[b].copy()
        return population[a].copy() if crowding[a] >= crowding[b] else population[b].copy()

    def _select_next_generation(self, combined_population):
        metrics = [self.evaluator.evaluate(mask) for mask in combined_population]
        vectors = [item["objective_vector"] for item in metrics]
        fronts = non_dominated_sort(vectors)
        selected_indices = []
        for front in fronts:
            if len(selected_indices) + len(front) <= self.population_size:
                selected_indices.extend(front)
            else:
                distances = crowding_distance(front, vectors)
                remaining = self.population_size - len(selected_indices)
                ordered = sorted(front, key=lambda idx: distances[idx], reverse=True)
                selected_indices.extend(ordered[:remaining])
                break
        return np.array([combined_population[idx].copy() for idx in selected_indices])

    def run(self):
        """Run MOGA and return Pareto front, representative best mask, and history."""
        population = np.array([self._random_mask() for _ in range(self.population_size)])
        history = []

        for _ in range(self.generations):
            _, _, rank, crowding = self._rank_and_crowding(population)
            offspring = []
            while len(offspring) < self.population_size:
                parent_a = self._tournament_select(population, rank, crowding)
                parent_b = self._tournament_select(population, rank, crowding)
                child_a, child_b = self._crossover(parent_a, parent_b)
                offspring.append(self._mutate(child_a))
                if len(offspring) < self.population_size:
                    offspring.append(self._mutate(child_b))
            combined = np.vstack([population, np.array(offspring)])
            population = self._select_next_generation(combined)
            scalar_best = max(self.evaluator.evaluate(mask)["fitness"] for mask in population)
            history.append(float(scalar_best))

        metrics = [self.evaluator.evaluate(mask) for mask in population]
        vectors = [item["objective_vector"] for item in metrics]
        fronts = non_dominated_sort(vectors)
        pareto_indices = fronts[0] if fronts else list(range(len(population)))
        pareto_masks = [population[idx].copy() for idx in pareto_indices]
        pareto_metrics = [metrics[idx].copy() for idx in pareto_indices]
        best_idx = int(np.argmax([item["fitness"] for item in pareto_metrics]))

        rows = []
        for mask, metric in zip(pareto_masks, pareto_metrics):
            row = {key: value for key, value in metric.items() if key != "objective_vector"}
            row["mask"] = "".join(mask.astype(str).tolist())
            rows.append(row)
        pareto_df = pd.DataFrame(rows).sort_values("fitness", ascending=False)

        return {
            "pareto_masks": pareto_masks,
            "pareto_metrics": pareto_metrics,
            "pareto_df": pareto_df,
            "best_mask": pareto_masks[best_idx],
            "best_metrics": pareto_metrics[best_idx],
            "history": history,
        }

