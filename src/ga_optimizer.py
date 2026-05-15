"""Binary Genetic Algorithm for sensor subset selection."""

from __future__ import annotations

import numpy as np

from .objective_functions import repair_mask


class GeneticAlgorithmOptimizer:
    """Genetic Algorithm with tournament selection, crossover, mutation, and elitism."""

    def __init__(
        self,
        evaluator,
        n_sensors: int,
        population_size: int = 28,
        generations: int = 24,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.08,
        tournament_size: int = 3,
        elitism: int = 2,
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
        self.tournament_size = tournament_size
        self.elitism = elitism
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

    def _initialize_population(self):
        return np.array([self._random_mask() for _ in range(self.population_size)])

    def _tournament_select(self, population, fitness_values):
        candidate_idx = self.rng.choice(len(population), size=self.tournament_size, replace=False)
        winner_idx = candidate_idx[np.argmax(fitness_values[candidate_idx])]
        return population[winner_idx].copy()

    def _crossover(self, parent_a, parent_b):
        if self.rng.random() > self.crossover_rate:
            return parent_a.copy(), parent_b.copy()
        point = self.rng.integers(1, self.n_sensors)
        child_a = np.concatenate([parent_a[:point], parent_b[point:]])
        child_b = np.concatenate([parent_b[:point], parent_a[point:]])
        return child_a, child_b

    def _mutate(self, mask):
        mutation_flags = self.rng.random(self.n_sensors) < self.mutation_rate
        mask = mask.copy()
        mask[mutation_flags] = 1 - mask[mutation_flags]
        return repair_mask(mask, self.evaluator.candidate_sensors, self.fixed_k, self.max_cost, self.rng)

    def run(self):
        """Run GA and return the best mask, metrics, and convergence history."""
        population = self._initialize_population()
        history = []
        best_mask = None
        best_metrics = None

        for _ in range(self.generations):
            metrics = [self.evaluator.evaluate(mask) for mask in population]
            fitness_values = np.array([item["fitness"] for item in metrics])
            generation_best_idx = int(np.argmax(fitness_values))
            if best_metrics is None or fitness_values[generation_best_idx] > best_metrics["fitness"]:
                best_mask = population[generation_best_idx].copy()
                best_metrics = metrics[generation_best_idx].copy()
            history.append(best_metrics["fitness"])

            elite_idx = np.argsort(fitness_values)[-self.elitism :]
            next_population = [population[idx].copy() for idx in elite_idx]
            while len(next_population) < self.population_size:
                parent_a = self._tournament_select(population, fitness_values)
                parent_b = self._tournament_select(population, fitness_values)
                child_a, child_b = self._crossover(parent_a, parent_b)
                next_population.append(self._mutate(child_a))
                if len(next_population) < self.population_size:
                    next_population.append(self._mutate(child_b))
            population = np.array(next_population)

        return {
            "best_mask": best_mask,
            "best_metrics": best_metrics,
            "history": history,
        }

