//! Verify bounded population behavior, deterministic replay, and truthful budget and invalid-input signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::population::*;
use designopt_point::{OptimizationStatus, RowBatchObjective};
use ndarray::{Array1, Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[test]
/// Named variation choices preserve the bounded callback domain and the hard budget.
fn alternative_strategies_remain_bounded_and_budgeted() {
    let bounds = square_bounds();
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let common = PopulationOptions {
        population_size: 6,
        max_iterations: 10,
        max_evaluations: Some(18),
        population_tolerance: None,
        sampling: PopulationSampling::LatinHypercube,
        ..PopulationOptions::default()
    };
    let differential = DifferentialEvolutionOptions {
        population: common.clone(),
        crossover: DifferentialCrossover::Binomial,
        crossover_probability: 0.0,
        ..DifferentialEvolutionOptions::default()
    };
    let result = differential_evolution(
        &mut quadratic_value,
        &bounds,
        None,
        &mut rng,
        &differential,
        None,
    )
    .unwrap();
    assert_eq!(result.status, PopulationStop::MaxEvaluations);
    assert_eq!(result.evaluations, 18);
    require_bounded_result(&result, &bounds);
    for crossover in [
        GeneticCrossover::Arithmetic,
        GeneticCrossover::VariableExchange,
    ] {
        let genetic = GeneticAlgorithmOptions {
            population: common.clone(),
            crossover,
            fitness: GeneticFitness::Rank,
            selection: GeneticSelection::Tournament { size: 3 },
            mutation: GeneticMutation::Gaussian {
                relative_scale: 0.1,
            },
            ..GeneticAlgorithmOptions::default()
        };
        let mut callbacks = 0;
        let mut objective = |point: ArrayView1<'_, f64>| {
            callbacks += 1;
            quadratic_value(point)
        };
        let result =
            genetic_algorithm(&mut objective, &bounds, None, &mut rng, &genetic, None).unwrap();
        assert!(matches!(
            result.status,
            PopulationStop::MaxEvaluations | PopulationStop::MaxIterations
        ));
        assert_eq!(result.evaluations, callbacks);
        assert!(result.evaluations <= 18);
        require_bounded_result(&result, &bounds);
    }
    let swarm = ParticleSwarmOptions {
        population: PopulationOptions {
            max_evaluations: Some(17),
            ..common
        },
        velocity_bounds: VelocityBounds::PerCoordinate(array![0.2, 0.3]),
        ..ParticleSwarmOptions::default()
    };
    let result =
        particle_swarm(&mut quadratic_value, &bounds, None, &mut rng, &swarm, None).unwrap();
    assert_eq!(result.status, PopulationStop::MaxEvaluations);
    assert_eq!(result.evaluations, 12);
    assert_eq!(result.n_iterations, 1);
    require_bounded_result(&result, &bounds);
}

#[test]
/// CMA-ES cannot claim convergence without enough finite offspring for its covariance update.
fn covariance_invalid_offspring_stop_without_false_convergence() {
    let bounds = square_bounds();
    let mut calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| -> Result<f64> {
        calls += 1;
        Ok(if calls <= 2 { 1.0 } else { f64::INFINITY })
    };
    let options = CovarianceMatrixAdaptationOptions {
        population_size: Some(4),
        invalid_objective: InvalidObjectivePolicy::Reject,
        ..CovarianceMatrixAdaptationOptions::default()
    };
    let result = covariance_matrix_adaptation(
        &mut objective,
        &bounds,
        array![1.0, 1.0].view(),
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.status, PopulationStop::InsufficientValidOffspring);
    assert_eq!(result.evaluations, 5);
    assert_eq!(result.invalid_evaluations, 3);
    assert_eq!(result.n_iterations, 1);
    assert!(result.feasible && !result.success);
}

#[test]
/// Signed zeros cannot move a mathematically dominated objective row into a better Pareto rank.
fn pareto_ranks_use_numerical_zero_equality() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[1.0], [0.0]];
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(if x[0] == 0.0 {
            array![0.0, -1.0]
        } else {
            array![-0.0, 0.0]
        })
    };
    let options = ParetoSearchOptions {
        population_size: 2,
        offspring_size: Some(1),
        max_iterations: 1,
        crossover_rate: 0.0,
        mutation_rate: 0.0,
        ..ParetoSearchOptions::default()
    };
    let result = pareto_search(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    )
    .unwrap();
    let step = &result.history[0];
    let values = &step.population.as_ref().unwrap().objectives;
    for (value, &rank) in values.iter().zip(step.selection_ranks.as_ref().unwrap()) {
        assert_eq!(
            rank,
            if value.as_ref().unwrap()[1] == -1.0 {
                0
            } else {
                1
            }
        );
    }
    assert_eq!(result.pareto_objectives, array![[0.0, -1.0]]);
}

/// Return a small square domain for scalar test objectives.
fn square_bounds() -> DesignBox {
    DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap()
}

/// Evaluate the nonnegative sphere objective at one finite two-coordinate design.
fn quadratic_value(point: ArrayView1<'_, f64>) -> Result<f64> {
    Ok(point.iter().map(|x| x * x).sum())
}

/// Assert that every retained row and finite incumbent stays inside the supplied domain.
fn require_bounded_result(result: &PopulationResult, bounds: &DesignBox) {
    for population in [&result.initial_population, &result.final_population]
        .into_iter()
        .flatten()
    {
        assert!(
            bounds
                .contains(population.points.view())
                .unwrap()
                .iter()
                .all(|x| *x)
        );
        assert_eq!(population.points.nrows(), population.objectives.len());
        assert!(
            population
                .objectives
                .iter()
                .flatten()
                .all(|x| x.is_finite())
        );
    }
    if let Some(point) = &result.point {
        assert!(
            bounds
                .contains(point.view().insert_axis(ndarray::Axis(0)))
                .unwrap()[0]
        );
        assert_eq!(
            quadratic_value(point.view()).unwrap(),
            result.objective_value.unwrap()
        );
    }
}

#[test]
/// Differential evolution improves a bounded incumbent and replays a caller-owned seed exactly.
fn differential_evolution_replays_and_keeps_strict_improvements() {
    let bounds = square_bounds();
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 12,
            max_iterations: 40,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let initial = array![[1.8, 1.8], [-1.8, 1.8], [1.8, -1.8]];
    let solve = || {
        differential_evolution(
            &mut quadratic_value,
            &bounds,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(23),
            &options,
            None,
        )
        .unwrap()
    };
    let first = solve();
    let replay = solve();
    assert_eq!(first.point, replay.point);
    assert_eq!(first.objective_value, replay.objective_value);
    assert_eq!(first.evaluations, replay.evaluations);
    assert!(first.objective_value.unwrap() < 0.01);
    assert_eq!(first.status, PopulationStop::MaxIterations);
    assert!(!first.success);
    let initial_values = &first.initial_population.as_ref().unwrap().objectives;
    let final_values = &first.final_population.as_ref().unwrap().objectives;
    assert!(
        initial_values
            .iter()
            .zip(final_values)
            .all(|(a, b)| b.unwrap() <= a.unwrap())
    );
    require_bounded_result(&first, &bounds);
}

#[test]
/// Particle memory retains the best evaluated scalar even if current particles later move away.
fn swarm_preserves_its_best_observation_with_fixed_coordinates() {
    let bounds = DesignBox::new(array![-2.0, 1.0], array![2.0, 1.0]).unwrap();
    let options = ParticleSwarmOptions {
        population: PopulationOptions {
            population_size: 5,
            max_iterations: 20,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        coefficients: SwarmCoefficients::SignedUniform,
        ..ParticleSwarmOptions::default()
    };
    let initial = array![[0.0, 1.0]];
    let result = particle_swarm(
        &mut quadratic_value,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.objective_value, Some(1.0));
    assert_eq!(result.evaluations, 105);
    assert!(
        result
            .history
            .iter()
            .all(|step| step.objective_value == Some(1.0))
    );
    require_bounded_result(&result, &bounds);
    let away_from_minimum = array![[1.5, 1.0], [1.4, 1.0], [1.3, 1.0], [1.2, 1.0], [1.1, 1.0]];
    let moving_options = ParticleSwarmOptions {
        coefficients: SwarmCoefficients::PositiveUniform,
        velocity_bounds: VelocityBounds::Explicit {
            lower: array![-0.3, 0.2],
            upper: array![0.3, 0.4],
        },
        ..options
    };
    let moved = particle_swarm(
        &mut quadratic_value,
        &bounds,
        Some(away_from_minimum.view()),
        &mut ChaCha8Rng::seed_from_u64(14),
        &moving_options,
        None,
    )
    .unwrap();
    assert!(moved.objective_value.unwrap() < 1.1f64.powi(2) + 1.0);
    require_bounded_result(&moved, &bounds);
}

#[test]
/// Genetic age replacement cannot erase a better observation from the returned incumbent.
fn genetic_algorithm_keeps_incumbent_across_age_replacement() {
    let bounds = square_bounds();
    let options = GeneticAlgorithmOptions {
        population: PopulationOptions {
            population_size: 5,
            max_iterations: 5,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        maximum_population_age: 0,
        crossover_rate: 0.0,
        mutation_rate: 1.0,
        ..GeneticAlgorithmOptions::default()
    };
    let initial = array![
        [0.0, 0.0],
        [1.0, 1.0],
        [-1.0, 1.0],
        [1.0, -1.0],
        [-1.0, -1.0]
    ];
    let result = genetic_algorithm(
        &mut quadratic_value,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(9),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.objective_value, Some(0.0));
    assert_eq!(result.evaluations, 30);
    assert!(
        result
            .final_population
            .as_ref()
            .unwrap()
            .objectives
            .iter()
            .all(|x| x.unwrap() > 0.0)
    );
    require_bounded_result(&result, &bounds);
}

#[test]
/// Full-covariance adaptation contracts a quadratic search while preserving a fixed coordinate.
fn covariance_adaptation_finds_a_quadratic_minimum() {
    let bounds = DesignBox::new(array![0.0, 0.0, 2.0], array![1.0, 1.0, 2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        Ok((x[0] - 0.3).powi(2) + 5.0 * (x[1] - x[0]).powi(2))
    };
    let options = CovarianceMatrixAdaptationOptions::default();
    let result = covariance_matrix_adaptation(
        &mut objective,
        &bounds,
        array![0.8, 0.8, 2.0].view(),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        None,
    )
    .unwrap();
    assert!(result.objective_value.unwrap() < 1e-12, "{:?}", result);
    assert_eq!(result.status, PopulationStop::SamplingSpread);
    assert!(result.success);
    assert_eq!(result.point.unwrap()[2], 2.0);
    assert!(result.evaluations <= options.max_evaluations);
    assert!(result.history.iter().all(|step| {
        step.population
            .as_ref()
            .unwrap()
            .points
            .column(2)
            .iter()
            .all(|x| *x == 2.0)
    }));
}

#[test]
/// Direct sampling checks a threshold after the full batch and enforces an explicit-point budget.
fn sampling_threshold_and_explicit_budget_remain_distinct() {
    let bounds = square_bounds();
    let points = array![[1.0, 1.0], [0.0, 0.0], [0.5, 0.5], [-1.0, -1.0]];
    let options = BruteForceOptions {
        max_evaluations: 3,
        batch_size: Some(3),
        objective_threshold: Some(0.0),
        ..BruteForceOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let result = brute_force_sampling(
        &mut quadratic_value,
        &bounds,
        Some(points.view()),
        &mut rng,
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.status, PopulationStop::ObjectiveThreshold);
    assert_eq!(result.evaluations, 3);
    assert!(result.success);
    let options = BruteForceOptions {
        objective_threshold: None,
        ..options
    };
    let capped = brute_force_sampling(
        &mut quadratic_value,
        &bounds,
        Some(points.view()),
        &mut rng,
        &options,
        None,
    )
    .unwrap();
    assert_eq!(capped.status, PopulationStop::MaxEvaluations);
    assert!(!capped.success);
    assert_eq!(capped.final_population.unwrap().points.nrows(), 3);
}

#[test]
/// Each direct-sampling batch record keeps only its own rows, in the scalar and the domain form.
fn sampling_batch_records_hold_every_sample_once() {
    let bounds = square_bounds();
    let points = array![
        [1.0, 1.0],
        [0.0, 0.0],
        [0.5, 0.5],
        [-1.0, -1.0],
        [0.25, 0.0]
    ];
    let options = BruteForceOptions {
        batch_size: Some(2),
        ..BruteForceOptions::default()
    };
    let result = brute_force_sampling(
        &mut quadratic_value,
        &bounds,
        Some(points.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    )
    .unwrap();
    let sizes: Vec<usize> = result
        .history
        .iter()
        .map(|record| record.population.as_ref().unwrap().points.nrows())
        .collect();
    assert_eq!(sizes, vec![2, 2, 1]);
    let recorded: Vec<f64> = result
        .history
        .iter()
        .flat_map(|record| record.population.as_ref().unwrap().points.iter().copied())
        .collect();
    assert_eq!(recorded, points.iter().copied().collect::<Vec<f64>>());

    let mut objective = |x: ArrayView1<'_, f64>| quadratic_value(x);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let domain = brute_force_sampling_with_domain(
        &mut problem,
        Some(points.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )
    .unwrap();
    let recorded: Vec<Vec<f64>> = domain
        .history
        .iter()
        .flat_map(|record| record.population.as_ref().unwrap().iter())
        .map(|candidate| candidate.point.to_vec())
        .collect();
    let expected: Vec<Vec<f64>> = points.rows().into_iter().map(|row| row.to_vec()).collect();
    assert_eq!(recorded, expected);
}

#[test]
/// A denied complete initialization retains its plan and manufactures no evaluated objective or feasibility.
fn zero_and_short_budgets_return_only_evaluated_evidence() {
    let bounds = square_bounds();
    let mut options = DifferentialEvolutionOptions::default();
    options.population.max_evaluations = Some(0);
    let zero = differential_evolution(
        &mut quadratic_value,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(zero.evaluations, 0);
    assert!(zero.point.is_some() && zero.objective_value.is_none());
    assert!(!zero.qualification_available);
    assert!(!zero.success && !zero.feasible);
    assert_eq!(zero.status, PopulationStop::MaxEvaluations);
    options.population.max_evaluations = Some(2);
    let partial = differential_evolution(
        &mut quadratic_value,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(partial.evaluations, 0);
    assert!(!partial.qualification_available);
    assert_eq!(partial.n_iterations, 0);
    assert_eq!(partial.final_population.unwrap().points.nrows(), 0);
    assert_eq!(
        partial.planned_initial_population.unwrap().nrows(),
        options.population.population_size
    );
    let cma_options = CovarianceMatrixAdaptationOptions {
        max_evaluations: 4,
        population_size: Some(4),
        ..CovarianceMatrixAdaptationOptions::default()
    };
    let cma = covariance_matrix_adaptation(
        &mut quadratic_value,
        &bounds,
        array![1.0, 1.0].view(),
        &mut ChaCha8Rng::seed_from_u64(1),
        &cma_options,
        None,
    )
    .unwrap();
    assert_eq!(cma.evaluations, 1);
    assert_eq!(cma.status, PopulationStop::MaxEvaluations);
    assert_eq!(cma.n_iterations, 0);
}

#[test]
/// Rejected nonfinite observations cannot create successful objective-range convergence.
fn invalid_objectives_are_explicit_and_callback_errors_propagate() {
    let bounds = square_bounds();
    let mut invalid = |_x: ArrayView1<'_, f64>| -> Result<f64> { Ok(f64::NAN) };
    let mut options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 4,
            max_iterations: 2,
            invalid_objective: InvalidObjectivePolicy::Reject,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let result = differential_evolution(
        &mut invalid,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.invalid_evaluations, result.evaluations);
    assert!(!result.success && !result.feasible);
    assert_eq!(result.status, PopulationStop::MaxIterations);
    assert!(
        result
            .final_population
            .unwrap()
            .objectives
            .iter()
            .all(Option::is_none)
    );
    options.population.invalid_objective = InvalidObjectivePolicy::Error;
    assert!(matches!(
        differential_evolution(
            &mut invalid,
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
            None
        ),
        Err(DesignOptError::Evaluation(_))
    ));
    let mut failure = |_x: ArrayView1<'_, f64>| -> Result<f64> {
        Err(DesignOptError::Evaluation("model failed".into()))
    };
    options.population.invalid_objective = InvalidObjectivePolicy::Reject;
    assert!(matches!(
        differential_evolution(
            &mut failure,
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
            None
        ),
        Err(DesignOptError::Evaluation(_))
    ));
}

#[test]
/// Optional history changes memory retention without changing the search or progress timing.
fn diagnostic_retention_does_not_change_search_or_callback_timing() {
    let bounds = square_bounds();
    let mut options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 8,
            max_iterations: 10,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let full = differential_evolution(
        &mut quadratic_value,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        None,
    )
    .unwrap();
    options.population.history = PopulationHistoryOptions {
        retain: false,
        populations: false,
        algorithm_details: false,
        ..PopulationHistoryOptions::default()
    };
    options.population.retain_populations = false;
    let mut callbacks = 0;
    let mut callback = |step: &PopulationIteration| {
        callbacks += 1;
        assert_eq!(step.iteration, callbacks);
        false
    };
    let compact = differential_evolution(
        &mut quadratic_value,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        Some(&mut callback),
    )
    .unwrap();
    assert_eq!(compact.point, full.point);
    assert_eq!(compact.evaluations, full.evaluations);
    assert_eq!(callbacks, 10);
    assert!(
        compact.history.is_empty()
            && compact.initial_population.is_none()
            && compact.final_population.is_none()
    );
    options.population.history.retain = true;
    options.population.history.stride = 3;
    options.population.history.limit = Some(3);
    let thinned = differential_evolution(
        &mut quadratic_value,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(
        thinned
            .history
            .iter()
            .map(|x| x.iteration)
            .collect::<Vec<_>>(),
        vec![6, 9, 10]
    );
}

#[test]
/// Pareto search returns only finite nondominated bounded observations and honors its call budget.
fn pareto_archive_has_tradeoffs_without_false_budget_success() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(array![x[0] * x[0], (1.0 - x[0]).powi(2)])
    };
    let options = ParetoSearchOptions {
        population_size: 8,
        max_iterations: 2,
        max_evaluations: Some(24),
        archive_size_limit: Some(12),
        ..ParetoSearchOptions::default()
    };
    let initial = array![[0.0], [1.0]];
    let result = pareto_search(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(8),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.status, PopulationStop::MaxIterations);
    assert_eq!(result.evaluations, 24);
    assert!(!result.success && result.feasible);
    assert!(result.pareto_designs.nrows() <= 12 && result.pareto_designs.nrows() >= 2);
    assert!(
        nondominated_mask(result.pareto_objectives.view(), 0.0)
            .unwrap()
            .iter()
            .all(|x| *x)
    );
    assert!(
        bounds
            .contains(result.pareto_designs.view())
            .unwrap()
            .iter()
            .all(|x| *x)
    );
    assert!(result.pareto_designs.column(0).iter().any(|x| *x == 0.0));
    assert!(result.pareto_designs.column(0).iter().any(|x| *x == 1.0));
    let capped = ParetoSearchOptions {
        max_evaluations: Some(15),
        ..options
    };
    let result = pareto_search(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(8),
        &capped,
        None,
    )
    .unwrap();
    assert_eq!(result.status, PopulationStop::MaxEvaluations);
    assert_eq!(result.evaluations, 8);
    assert_eq!(result.n_iterations, 0);
}

#[test]
/// Dominance tolerance requires exact weak improvement and preserves duplicates as nondominated.
fn nondominance_uses_exact_weak_comparisons_and_significant_improvement() {
    let values = array![[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.01, 0.99]];
    assert_eq!(
        nondominated_mask(values.view(), 0.05).unwrap(),
        array![true, true, false, true, true]
    );
    let empty = Array2::<f64>::zeros((0, 2));
    assert!(nondominated_mask(empty.view(), 0.0).unwrap().is_empty());
    assert!(nondominated_mask(array![[f64::NAN, 0.0]].view(), 0.0).is_err());
}

#[test]
/// A stable Pareto archive stops with the convergence status after its stall window, and callbacks keep their width.
fn pareto_stall_and_dimension_validation_provide_truthful_signals() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.0], [1.0]];
    let mut objective =
        |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![x[0], 1.0 - x[0]]) };
    let options = ParetoSearchOptions {
        population_size: 2,
        max_iterations: 10,
        crossover_rate: 0.0,
        mutation_rate: 0.0,
        max_stall_iterations: 2,
        ..ParetoSearchOptions::default()
    };
    let result = pareto_search(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.status, PopulationStop::ArchiveStall);
    assert_eq!(result.solver_status.as_str(), "archive_stall");
    assert_eq!(result.public_status(), OptimizationStatus::Converged);
    assert!(result.success);
    assert!(result.feasible && result.pareto_designs.nrows() > 0);
    assert_eq!(result.n_iterations, 2);
    let mut calls = 0;
    let mut changing = |_x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        calls += 1;
        Ok(Array1::zeros(if calls == 1 { 2 } else { 3 }))
    };
    assert!(matches!(
        pareto_search(
            &mut changing,
            &bounds,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            None
        ),
        Err(DesignOptError::Evaluation(_))
    ));
    // The domain route reports the same callback fault with the same error kind.
    let mut one_column = |_x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![0.0]) };
    let mut problem = ParetoProblem::new(&mut one_column, &bounds);
    assert!(matches!(
        pareto_search_with_domain(
            &mut problem,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            &PopulationFeasibilityOptions::default(),
            None
        ),
        Err(DesignOptError::Evaluation(_))
    ));
}

/// ParetoSearchOptions::validate accepts the defaults and rejects a population of one.
#[test]
fn pareto_options_validate_without_a_box() {
    assert!(ParetoSearchOptions::default().validate().is_ok());
    let single = ParetoSearchOptions {
        population_size: 1,
        ..ParetoSearchOptions::default()
    };
    assert!(matches!(
        single.validate(),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Differential evolution has no default evaluation cap and runs past 100000 callback rows, as in DesignOptPy.
#[test]
fn differential_evolution_default_has_no_evaluation_cap() {
    let bounds = square_bounds();
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 4,
            max_iterations: 30_000,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    // A constant objective never improves, so every iteration keeps evaluating changed trial rows.
    let mut constant = |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(1.0) };
    let result =
        differential_evolution(&mut constant, &bounds, None, &mut rng, &options, None).unwrap();
    assert_eq!(result.status, PopulationStop::MaxIterations);
    assert!(result.evaluations > 100_000, "{}", result.evaluations);
}

/// The default genetic algorithm returns an error for a raw positive-infinite objective.
#[test]
fn genetic_default_returns_an_error_for_a_nonfinite_objective() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(f64::INFINITY) };
    let result = genetic_algorithm(
        &mut objective,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &GeneticAlgorithmOptions::default(),
        None,
    );
    assert!(matches!(result, Err(DesignOptError::Evaluation(_))));
}

/// Scalar sampling evaluates a supplied design first, inside the same budget.
#[test]
fn scalar_sampling_evaluates_initial_designs_first_inside_its_budget() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let observed = std::cell::RefCell::new(Vec::new());
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        observed.borrow_mut().push(x[0]);
        Ok(x[0])
    };
    let options = BruteForceOptions {
        max_evaluations: 3,
        initial_designs: Some(array![[0.25]]),
        ..Default::default()
    };
    let result = brute_force_sampling(
        &mut objective,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.evaluations, 3);
    assert_eq!(observed.borrow()[0], 0.25);
    let too_many = BruteForceOptions {
        max_evaluations: 1,
        initial_designs: Some(array![[0.25], [0.5]]),
        ..Default::default()
    };
    let rejected = brute_force_sampling(
        &mut objective,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &too_many,
        None,
    );
    assert!(matches!(rejected, Err(DesignOptError::InvalidInput(_))));
}

/// A contracted CMA-ES distribution with flat values converges instead of reporting a numerical error.
#[test]
fn covariance_adaptation_tests_convergence_before_numerical_range() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(1.0) };
    let options = CovarianceMatrixAdaptationOptions {
        initial_step_size: 1e-320,
        ..Default::default()
    };
    let result = covariance_matrix_adaptation(
        &mut objective,
        &bounds,
        array![0.5, 0.5].view(),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.status, PopulationStop::SamplingSpread);
    assert!(result.success);
}

/// A row-batch objective receives each generation in one call and gives the scalar search result.
#[test]
fn row_batch_objective_receives_each_generation_in_one_call() {
    let bounds = square_bounds();
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 6,
            max_iterations: 5,
            population_tolerance: None,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let bowl = |x: ArrayView1<'_, f64>| (x[0] - 0.2).powi(2) + (x[1] + 0.1).powi(2);
    let mut scalar = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(bowl(x)) };
    let expected = differential_evolution(
        &mut scalar,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        None,
    )
    .unwrap();
    let mut calls = 0;
    let mut rows = RowBatchObjective::new(|points: ndarray::ArrayView2<'_, f64>| {
        calls += 1;
        Ok(points.rows().into_iter().map(bowl).collect::<Array1<f64>>())
    });
    let result = differential_evolution(
        &mut rows,
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        None,
    )
    .unwrap();
    assert_eq!(result.point, expected.point);
    assert_eq!(result.objective_value, expected.objective_value);
    assert_eq!(result.counts.objective, expected.counts.objective);
    // Initialization and five generations; each generation evaluates only its changed trials.
    assert_eq!(calls, 6);
    assert_eq!(result.counts.objective_batches, 6);
    assert_eq!(expected.counts.objective_batches, expected.counts.objective);
}
