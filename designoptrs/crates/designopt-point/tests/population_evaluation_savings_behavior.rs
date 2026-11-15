//! Verify the options that save model calls in the domain population solvers.
//!
//! Each option is off by default. These tests protect the saved calls and the evidence that the
//! options report: skipped objectives, reused observations, and a skipped final archive check.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignBox, Result};
use designopt_point::OptimizationStatus;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array1, Array2, ArrayView1, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return small differential-evolution options without a spread stop.
fn evolution_options() -> DifferentialEvolutionOptions {
    DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 8,
            max_iterations: 6,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    }
}

/// Under `Skip`, the constraints run first and only designs that meet them call the objective.
/// Infeasible candidates report a skipped objective. The genetic algorithm rejects the option.
/// It protects against an objective call at a violating design, and against a skipped objective
/// that looks like an invalid observation.
#[test]
fn constraints_first_skips_the_objective_at_violating_designs() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let objective_calls = Cell::new(0);
    let feasible_calls = Cell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        objective_calls.set(objective_calls.get() + 1);
        Ok((x[0] - 0.2).powi(2) + (x[1] - 0.7).powi(2))
    };
    let mut residual = |x: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
        if x[0] <= 0.5 {
            feasible_calls.set(feasible_calls.get() + 1);
        }
        ConstraintResiduals::new(array![x[0] - 0.5], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residual,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let feasibility = PopulationFeasibilityOptions {
        infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
        ..PopulationFeasibilityOptions::default()
    };
    let result = differential_evolution_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(5),
        &evolution_options(),
        &feasibility,
        None,
    )
    .unwrap();
    assert_eq!(result.counts.objective, feasible_calls.get());
    assert_eq!(result.counts.objective, objective_calls.get());
    assert!(result.counts.objective < result.counts.constraints);
    assert!(result.feasible);
    for candidate in result.final_population.as_ref().unwrap() {
        assert_eq!(candidate.objective_skipped, !candidate.physically_feasible);
        assert_eq!(
            candidate.objective_value.is_none(),
            candidate.objective_skipped
        );
    }
    assert_eq!(result.invalid_objectives, 0);
    // Pareto search follows the same order for its vector objective.
    objective_calls.set(0);
    feasible_calls.set(0);
    let mut vector = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        objective_calls.set(objective_calls.get() + 1);
        Ok(array![x[0], 1.0 - x[0] + x[1]])
    };
    let mut problem = ParetoProblem::new(&mut vector, &bounds);
    problem.constraints = Some(&mut constraints);
    let pareto = pareto_search_with_domain(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(5),
        &ParetoSearchOptions {
            population_size: 8,
            max_iterations: 4,
            ..ParetoSearchOptions::default()
        },
        &feasibility,
        None,
    )
    .unwrap();
    let archive = pareto.archive.len();
    assert_eq!(pareto.counts.objective, objective_calls.get());
    // The final check calls the constraints once more for each archive row.
    assert_eq!(pareto.counts.objective + archive, feasible_calls.get());
    assert!(pareto.counts.objective + archive < pareto.counts.constraints);
    assert!(
        pareto
            .final_population
            .unwrap()
            .iter()
            .all(|row| row.objective_skipped == !row.physically_feasible)
    );
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    assert!(
        genetic_algorithm_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(5),
            &GeneticAlgorithmOptions::default(),
            &feasibility,
            None,
        )
        .is_err()
    );
}

/// On an integer lattice, equal projected designs reuse their first observation. The search
/// itself does not change, because evaluation draws no random numbers and the models are
/// deterministic: the reused and the fresh observations together equal the default calls.
/// It protects against a reused design that changes the search or is charged to the budget.
#[test]
fn equal_designs_reuse_their_first_observation() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![3.0, 3.0]).unwrap();
    let mut objective =
        |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2)) };
    let mut run = |reuse: bool| {
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.integer_variables = vec![0, 1];
        let feasibility = PopulationFeasibilityOptions {
            reuse_equal_designs: reuse,
            ..PopulationFeasibilityOptions::default()
        };
        differential_evolution_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(8),
            &evolution_options(),
            &feasibility,
            None,
        )
        .unwrap()
    };
    let fresh = run(false);
    let reused = run(true);
    assert_eq!(fresh.reused_evaluations, 0);
    assert!(reused.reused_evaluations > 0);
    assert_eq!(
        reused.counts.objective + reused.reused_evaluations,
        fresh.counts.objective
    );
    // Sixteen lattice points bound the number of distinct designs.
    assert!(reused.counts.objective <= 16);
    assert_eq!(reused.point, fresh.point);
    assert_eq!(reused.objective_value, fresh.objective_value);
    assert_eq!(reused.status, fresh.status);
    // The genetic algorithm also reuses equal siblings and designs of earlier generations, and
    // marks every reused row in its details.
    let mut genetic = |reuse: bool| {
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.integer_variables = vec![0, 1];
        let feasibility = PopulationFeasibilityOptions {
            reuse_equal_designs: reuse,
            ..PopulationFeasibilityOptions::default()
        };
        let options = GeneticAlgorithmOptions {
            population: evolution_options().population,
            ..GeneticAlgorithmOptions::default()
        };
        genetic_algorithm_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(8),
            &options,
            &feasibility,
            None,
        )
        .unwrap()
    };
    let reused_rows = |result: &FeasiblePopulationResult| -> usize {
        result
            .history
            .iter()
            .map(|record| match &record.details {
                Some(PopulationDetails::Genetic {
                    evaluation_is_reused,
                    ..
                }) => evaluation_is_reused.iter().filter(|x| **x).count(),
                _ => 0,
            })
            .sum()
    };
    let fresh = genetic(false);
    let reused = genetic(true);
    assert!(reused.reused_evaluations > 0);
    assert_eq!(
        reused.counts.objective + reused.reused_evaluations,
        fresh.counts.objective
    );
    // Initialization reuses equal initial designs too; it has no genetic details.
    let initial = reused.initial_population.as_ref().unwrap();
    let initial_repeats = (0..initial.len())
        .filter(|&i| (0..i).any(|j| initial[j].point == initial[i].point))
        .count();
    assert_eq!(
        reused_rows(&reused) + initial_repeats,
        reused_rows(&fresh) + reused.reused_evaluations
    );
    assert_eq!(reused.point, fresh.point);
    assert_eq!(reused.status, fresh.status);
}

/// Without the final archive check, the result keeps the observed archive and its search value,
/// saves one constraint call per archive row, and says that no final check took place.
/// It protects the explicit signal of the skipped check and the success of a reached target.
#[test]
fn skipped_final_check_keeps_the_observed_archive() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.0], [0.5], [1.0]];
    let mut objective =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0], 1.0 - x[0]]) };
    let calls = Cell::new(0);
    // Accept every search observation, then reject the middle row in a final check.
    let mut residuals = |x: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        let violated = calls.get() > 3 && x[0] == 0.5;
        ConstraintResiduals::new(array![if violated { 1.0 } else { -1.0 }], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
    )
    .unwrap();
    let options = ParetoSearchOptions {
        population_size: 3,
        max_iterations: 5,
        max_stall_iterations: 2,
        hypervolume_target: Some(HypervolumeTarget {
            reference_point: array![1.1, 1.1],
            target: 0.4,
        }),
        ..ParetoSearchOptions::default()
    };
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    problem.verify_final_archive = false;
    let result = pareto_search_with_domain(
        &mut problem,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    // Three search rows, and no final constraint call.
    assert_eq!(result.counts.constraints, 3);
    assert_eq!(result.archive.len(), 3);
    assert!(result.verification_rejections.is_empty());
    assert!(!result.archive_verification_complete && !result.verify_final_archive);
    // The search staircase is 1.1*0.1 + 0.6*0.5 + 0.1*0.5 = 0.46.
    assert!((result.final_hypervolume.unwrap() - 0.46).abs() < 1e-12);
    assert!(result.success);
    assert_eq!(
        result.public_status(),
        OptimizationStatus::ObjectiveThreshold
    );
}

/// The scalar genetic algorithm reuses every earlier observation under `reuse_equal_designs`.
///
/// Variable-exchange crossover without mutation only recombines the integer start coordinates, so
/// designs repeat after they leave the population. It protects against a reuse that changes the
/// search path or the result, that saves no call, or that leaves reused rows unmarked.
#[test]
fn scalar_genetic_reuse_keeps_the_path_with_fewer_calls() {
    let bounds = DesignBox::new(Array1::zeros(3), Array1::from_elem(3, 3.0)).unwrap();
    let mut draw = ChaCha8Rng::seed_from_u64(2);
    let initial = Array2::from_shape_fn((12, 3), |_| f64::from(draw.random_range(0_u8..4)));
    let solve = |reuse_equal_designs: bool| {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            Ok((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2) + (x[2] - 1.0).powi(2))
        };
        let options = GeneticAlgorithmOptions {
            population: PopulationOptions {
                population_size: 12,
                max_iterations: 30,
                population_tolerance: None,
                ..PopulationOptions::default()
            },
            mutation_rate: 0.0,
            crossover: GeneticCrossover::VariableExchange,
            selection: GeneticSelection::Tournament { size: 2 },
            fitness: GeneticFitness::Rank,
            reuse_equal_designs,
            ..GeneticAlgorithmOptions::default()
        };
        genetic_algorithm(
            &mut objective,
            &bounds,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            None,
        )
        .unwrap()
    };
    let reused_rows = |result: &PopulationResult| -> usize {
        result
            .history
            .iter()
            .filter_map(|record| match &record.details {
                Some(PopulationDetails::Genetic {
                    evaluation_is_reused,
                    ..
                }) => Some(
                    evaluation_is_reused
                        .iter()
                        .filter(|&&reused| reused)
                        .count(),
                ),
                _ => None,
            })
            .sum()
    };
    let fresh = solve(false);
    let reused = solve(true);
    assert_eq!(reused.status, fresh.status);
    assert_eq!(reused.point, fresh.point);
    assert_eq!(reused.objective_value, fresh.objective_value);
    assert_eq!(reused.n_iterations, fresh.n_iterations);
    let saved = fresh.counts.objective - reused.counts.objective;
    assert!(saved > 0, "no call was saved");
    assert_eq!(reused_rows(&reused), reused_rows(&fresh) + saved);
}
