"""Run the full Bridge SHM sensor deployment optimization pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline_model import train_and_evaluate_baselines
from src.data_loader import load_and_process_dataset
from src.evaluation import metrics_row, random_layout_baseline, write_final_report
from src.ga_optimizer import GeneticAlgorithmOptimizer
from src.moga_optimizer import MultiObjectiveGeneticAlgorithm
from src.objective_functions import ObjectiveEvaluator
from src.pso_optimizer import BinaryParticleSwarmOptimizer
from src.sensor_simulation import create_candidate_sensors, simulate_sensor_level_features
from src.visualization import (
    plot_confusion_matrix,
    plot_convergence,
    plot_modal_frequency_distribution,
    plot_modal_scatter_matrix,
    plot_optimization_comparison,
    plot_pareto_front,
    plot_sensor_network,
)


RANDOM_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_ZIP = PROJECT_ROOT / "data" / "raw" / "2xnn95rpb5-1.zip"
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "bridge_modal_frequency_dataset.csv"
SYNTHETIC_CSV = PROJECT_ROOT / "data" / "synthetic" / "simulated_bridge_sensor_network.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"


def ensure_directories() -> None:
    """Create required output and data directories."""
    for path in [
        RAW_ZIP.parent,
        PROCESSED_CSV.parent,
        SYNTHETIC_CSV.parent,
        FIGURES_DIR,
        TABLES_DIR,
        MODELS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def run_ga_pso_experiments(evaluator: ObjectiveEvaluator, candidate_sensors: pd.DataFrame):
    """Run GA and PSO for fixed sensor counts and a max-cost setting."""
    total_cost = float(candidate_sensors["cost"].sum())
    constraints = [
        ("k=3", 3, None),
        ("k=4", 4, None),
        ("k=5", 5, None),
        ("k=6", 6, None),
        ("max_cost_45pct", None, total_cost * 0.45),
    ]
    ga_rows = []
    pso_rows = []
    best_ga = None
    best_pso = None

    for idx, (experiment, fixed_k, max_cost) in enumerate(constraints):
        ga = GeneticAlgorithmOptimizer(
            evaluator=evaluator,
            n_sensors=len(candidate_sensors),
            fixed_k=fixed_k,
            max_cost=max_cost,
            population_size=28,
            generations=24,
            random_state=RANDOM_SEED + idx,
        )
        ga_result = ga.run()
        ga_rows.append(metrics_row("GA", ga_result["best_metrics"], ga_result["best_mask"], experiment))
        if best_ga is None or ga_result["best_metrics"]["fitness"] > best_ga["best_metrics"]["fitness"]:
            best_ga = ga_result

        pso = BinaryParticleSwarmOptimizer(
            evaluator=evaluator,
            n_sensors=len(candidate_sensors),
            fixed_k=fixed_k,
            max_cost=max_cost,
            swarm_size=28,
            iterations=24,
            random_state=RANDOM_SEED + 100 + idx,
        )
        pso_result = pso.run()
        pso_rows.append(metrics_row("PSO", pso_result["best_metrics"], pso_result["best_mask"], experiment))
        if best_pso is None or pso_result["best_metrics"]["fitness"] > best_pso["best_metrics"]["fitness"]:
            best_pso = pso_result

    ga_df = pd.DataFrame(ga_rows).sort_values("fitness", ascending=False)
    pso_df = pd.DataFrame(pso_rows).sort_values("fitness", ascending=False)
    ga_df.to_csv(TABLES_DIR / "ga_results.csv", index=False)
    pso_df.to_csv(TABLES_DIR / "pso_results.csv", index=False)
    return ga_df, pso_df, best_ga, best_pso


def run_moga_experiment(evaluator: ObjectiveEvaluator, candidate_sensors: pd.DataFrame):
    """Run MOGA with a deployment cost constraint and save Pareto solutions."""
    max_cost = float(candidate_sensors["cost"].sum()) * 0.45
    moga = MultiObjectiveGeneticAlgorithm(
        evaluator=evaluator,
        n_sensors=len(candidate_sensors),
        population_size=36,
        generations=28,
        max_cost=max_cost,
        random_state=RANDOM_SEED + 200,
    )
    result = moga.run()
    result["pareto_df"].to_csv(TABLES_DIR / "moga_pareto_solutions.csv", index=False)
    return result


def build_final_comparison(
    baseline_results: pd.DataFrame,
    random_result: dict,
    best_ga: dict,
    best_pso: dict,
    moga_result: dict,
) -> pd.DataFrame:
    """Create the final method comparison table."""
    best_baseline = baseline_results.sort_values("test_macro_f1", ascending=False).iloc[0]
    rows = [
        {
            "method": f"Baseline ({best_baseline['model']})",
            "macro_f1": float(best_baseline["test_macro_f1"]),
            "accuracy": float(best_baseline["test_accuracy"]),
            "fitness": float(best_baseline["test_macro_f1"]),
            "deployment_cost": 0.0,
            "sensor_count": 0,
            "selected_sensors": "Real modal features only",
        },
        metrics_row("Random layout", random_result["best_metrics"], random_result["best_mask"], "k=4"),
        metrics_row("GA", best_ga["best_metrics"], best_ga["best_mask"], "best"),
        metrics_row("PSO", best_pso["best_metrics"], best_pso["best_mask"], "best"),
        metrics_row("MOGA", moga_result["best_metrics"], moga_result["best_mask"], "Pareto representative"),
    ]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(TABLES_DIR / "final_comparison_table.csv", index=False)
    return comparison


def main() -> int:
    """Run all project stages and save outputs."""
    ensure_directories()
    np.random.seed(RANDOM_SEED)

    try:
        modal_df = load_and_process_dataset(RAW_ZIP, PROCESSED_CSV)
    except FileNotFoundError as exc:
        print(exc)
        return 1

    modal_df.head(12).to_csv(TABLES_DIR / "processed_dataset_preview.csv", index=False)
    plot_modal_frequency_distribution(modal_df, FIGURES_DIR / "modal_frequency_distribution.png")
    plot_modal_frequency_distribution(modal_df, FIGURES_DIR / "feature_distribution.png")
    plot_modal_scatter_matrix(modal_df, FIGURES_DIR / "modal_frequency_scatter_matrix.png")

    baseline_results, _, baseline_report = train_and_evaluate_baselines(
        modal_df,
        tables_dir=TABLES_DIR,
        models_dir=MODELS_DIR,
        random_state=RANDOM_SEED,
    )
    plot_confusion_matrix(baseline_report["confusion_matrix"], FIGURES_DIR / "baseline_confusion_matrix.png")
    plot_confusion_matrix(baseline_report["confusion_matrix"], FIGURES_DIR / "confusion_matrix_best_baseline.png")

    candidate_sensors = create_candidate_sensors(random_state=RANDOM_SEED)
    candidate_sensors.to_csv(TABLES_DIR / "sensor_candidate_table.csv", index=False)
    candidate_sensors.to_csv(PROJECT_ROOT / "data" / "synthetic" / "simulated_sensor_candidate_table.csv", index=False)
    plot_sensor_network(
        candidate_sensors,
        FIGURES_DIR / "sensor_network_all_candidates.png",
        title="All Simulated Candidate Sensor Locations",
    )

    sensor_dataset = simulate_sensor_level_features(
        modal_df,
        candidate_sensors,
        output_csv_path=SYNTHETIC_CSV,
        random_state=RANDOM_SEED,
    )
    evaluator = ObjectiveEvaluator(sensor_dataset, candidate_sensors, random_state=RANDOM_SEED)

    random_result = random_layout_baseline(evaluator, n_trials=60, fixed_k=4, random_state=RANDOM_SEED)
    ga_results, pso_results, best_ga, best_pso = run_ga_pso_experiments(evaluator, candidate_sensors)
    moga_result = run_moga_experiment(evaluator, candidate_sensors)

    plot_sensor_network(
        candidate_sensors,
        FIGURES_DIR / "selected_sensor_layout_ga.png",
        selected_mask=best_ga["best_mask"],
        title="Selected Sensor Layout: GA",
    )
    plot_sensor_network(
        candidate_sensors,
        FIGURES_DIR / "selected_sensor_layout_pso.png",
        selected_mask=best_pso["best_mask"],
        title="Selected Sensor Layout: PSO",
    )
    plot_sensor_network(
        candidate_sensors,
        FIGURES_DIR / "selected_sensor_layout_moga.png",
        selected_mask=moga_result["best_mask"],
        title="Selected Sensor Layout: MOGA Representative",
    )
    plot_convergence(best_ga["history"], FIGURES_DIR / "ga_convergence_curve.png", "GA Convergence Curve")
    plot_convergence(best_pso["history"], FIGURES_DIR / "pso_convergence_curve.png", "PSO Convergence Curve")
    plot_pareto_front(moga_result["pareto_df"], FIGURES_DIR / "moga_pareto_front.png")

    final_comparison = build_final_comparison(
        baseline_results,
        random_result,
        best_ga,
        best_pso,
        moga_result,
    )
    plot_optimization_comparison(final_comparison, FIGURES_DIR / "optimization_comparison_bar_chart.png")
    write_final_report(
        PROJECT_ROOT / "outputs" / "final_report.md",
        baseline_results,
        ga_results,
        pso_results,
        moga_result["pareto_df"],
        final_comparison,
    )

    print("Pipeline completed successfully.")
    print(f"Processed dataset: {PROCESSED_CSV}")
    print(f"Synthetic sensor dataset: {SYNTHETIC_CSV}")
    print(f"Final report: {PROJECT_ROOT / 'outputs' / 'final_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
