//! Protect population operator, projection, reuse, and budget decisions.
//!
//! Small explicit populations expose callback counts, projection, and ordinary stopping behavior.
//! These cases do not establish global convergence or cross-language random-stream identity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::accounting::{EvaluationBudget, EvaluationLedger};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array2, ArrayView1, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Zero crossover still forces a donor coordinate, excludes the target, and reuses equal projected trials.
#[test]
fn differential_trials_use_other_sources_and_reuse_equal_integer_rows() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok(point.sum());
    let mut options = DifferentialEvolutionOptions::default();
    options.population.population_size = 4;
    options.population.max_iterations = 1;
    options.crossover_probability = 0.0;
    options.mutation_factor = 2.0;
    let result = differential_evolution(
        &mut objective,
        &bounds,
        Some(array![[0.1, 0.2], [0.2, 0.7], [0.6, 0.4], [0.8, 0.9]].view()),
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        None,
    )?;
    let Some(PopulationDetails::DifferentialEvolution {
        donor_indices,
        forced_coordinates,
        donor_coordinates,
        donors,
        trials,
        starting_population,
        ..
    }) = &result.history[0].details
    else {
        panic!("missing differential evidence");
    };
    for row in 0..4 {
        assert!(!donor_indices[row].contains(&row));
        assert_ne!(donor_indices[row][0], donor_indices[row][1]);
        assert_ne!(donor_indices[row][0], donor_indices[row][2]);
        assert_ne!(donor_indices[row][1], donor_indices[row][2]);
        assert_eq!(
            donor_coordinates
                .row(row)
                .iter()
                .filter(|value| **value)
                .count(),
            1
        );
        assert!(donor_coordinates[(row, forced_coordinates[row].unwrap())]);
        let [a, b, c] = donor_indices[row];
        for column in 0..2 {
            let expected = (starting_population[(a, column)]
                + 2.0 * (starting_population[(b, column)] - starting_population[(c, column)]))
                .clamp(0.0, 1.0);
            assert_eq!(donors[(row, column)], expected);
        }
    }
    let changed = trials
        .rows()
        .into_iter()
        .zip(starting_population.rows())
        .filter(|(trial, target)| trial != target)
        .count();
    assert_eq!(result.evaluations, 4 + changed);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0, 1];
    let equal = differential_evolution_with_domain(
        &mut problem,
        Some(Array2::zeros((4, 2)).view()),
        &mut ChaCha8Rng::seed_from_u64(7),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )?;
    assert_eq!(equal.counts.objective, 4);
    assert_eq!(equal.n_iterations, 1);
    Ok(())
}

/// Fitness helpers admit rejected positive infinity, exponent zero, and safe positive reciprocal weights.
#[test]
fn genetic_fitness_preserves_rejection_and_tiny_positive_weights() -> Result<()> {
    assert_eq!(
        normalized_fitness(array![2.0, f64::INFINITY, 1.0].view(), 0.0)?,
        array![1.0, 0.0, 1.0]
    );
    assert!(normalized_fitness(array![f64::INFINITY].view(), 1.0).is_err());
    assert!(normalized_fitness(array![f64::NEG_INFINITY, 1.0].view(), 1.0).is_err());
    assert_eq!(
        inverse_fitness(array![1e-310, 2e-310].view())?,
        array![1.0, 0.5]
    );
    assert!(inverse_fitness(array![1.0, 0.0].view()).is_err());
    Ok(())
}

/// A singleton genetic run continues while mutation produces a large best-objective change.
#[test]
fn singleton_genetic_default_uses_successive_best_values() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok(point[0]);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let mut options = GeneticAlgorithmOptions::default();
    options.population.population_size = 1;
    options.population.max_iterations = 5;
    options.crossover_rate = 0.0;
    options.mutation_rate = 1.0;
    let mut mutation =
        |parents: ndarray::ArrayView2<'_, f64>, _: &DesignBox, _: &mut dyn RngCore| {
            Ok(parents.mapv(|value| value - 0.1))
        };
    let result = genetic_algorithm_with_callbacks(
        &mut problem,
        Some(array![[0.9]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        &PopulationFeasibilityOptions::default(),
        &mut PopulationCallbacks::default(),
        &mut GeneticOperators {
            mutation: Some(&mut mutation),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
    assert_eq!(result.n_iterations, 5);
    assert!((result.objective_value.unwrap() - 0.4).abs() < 1e-14);
    Ok(())
}

/// Repeated projected genetic proposals reuse current observations while unchanged age replacements retain their age.
#[test]
fn genetic_reuses_current_rows_and_skips_empty_mutation_callbacks() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![2.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok(point[0]);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let mut options = GeneticAlgorithmOptions::default();
    options.population.population_size = 2;
    options.population.max_iterations = 2;
    options.population.population_tolerance = None;
    options.crossover_rate = 0.0;
    options.mutation_rate = 1.0;
    let mut mutation =
        |parents: ndarray::ArrayView2<'_, f64>, _: &DesignBox, _: &mut dyn RngCore| {
            Ok(parents.mapv(|value| value + 0.1))
        };
    let reused = genetic_algorithm_with_callbacks(
        &mut problem,
        Some(array![[0.0], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        &PopulationFeasibilityOptions::default(),
        &mut PopulationCallbacks::default(),
        &mut GeneticOperators {
            mutation: Some(&mut mutation),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(reused.counts.objective, 2);
    let Some(PopulationDetails::Genetic {
        evaluation_is_reused,
        ..
    }) = &reused.history[0].details
    else {
        panic!("missing genetic evidence");
    };
    assert_eq!(evaluation_is_reused, &[true, true]);
    options.mutation_rate = 0.0;
    options.maximum_population_age = 0;
    let mut never = |_: ndarray::ArrayView2<'_, f64>,
                     _: &DesignBox,
                     _: &mut dyn RngCore|
     -> Result<Array2<f64>> {
        panic!("empty mutation selection must not invoke its callback")
    };
    let unchanged = genetic_algorithm_with_callbacks(
        &mut problem,
        Some(array![[0.0], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        &PopulationFeasibilityOptions::default(),
        &mut PopulationCallbacks::default(),
        &mut GeneticOperators {
            mutation: Some(&mut never),
            ..Default::default()
        },
        None,
    )?;
    let Some(PopulationDetails::Genetic { ages, .. }) = &unchanged.history[1].details else {
        panic!("missing genetic ages");
    };
    assert_eq!(ages, &[3, 3]);
    Ok(())
}

/// Absorbing one crossed boundary leaves other velocity coordinates moving independently.
#[test]
fn swarm_absorbs_only_crossed_coordinates() -> Result<()> {
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let mut options = ParticleSwarmOptions::default();
    options.population.population_size = 1;
    options.population.max_iterations = 2;
    options.population.population_tolerance = None;
    options.inertia = 1.0;
    options.cognitive = 0.0;
    options.social = 0.0;
    let mut velocity = |limits: &DesignBox, count: usize, _: &mut dyn RngCore| {
        assert_eq!(limits.lower(), &array![-0.8, -0.8]);
        assert_eq!(count, 1);
        Ok(array![[-0.4, 0.5]])
    };
    let result = particle_swarm_with_velocity_sampling(
        &mut |point: ArrayView1<'_, f64>| Ok(point[1]),
        &bounds,
        Some(array![[-2.0, 0.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        Some(&mut velocity),
        None,
    )?;
    assert_eq!(result.final_population.unwrap().points, array![[-2.0, 1.0]]);
    Ok(())
}

/// Continuous swarm velocity survives integer rounding rather than being replaced by rounded displacement.
#[test]
fn integer_swarm_keeps_continuous_velocity_memory() -> Result<()> {
    let bounds = DesignBox::new(array![-2.0], array![2.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok(-point[0]);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let mut options = ParticleSwarmOptions::default();
    options.population.population_size = 1;
    options.population.max_iterations = 2;
    options.population.population_tolerance = None;
    options.inertia = 1.5;
    options.cognitive = 0.0;
    options.social = 0.0;
    options.velocity_bounds = VelocityBounds::Magnitude(0.25);
    let mut velocity = |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.25]]);
    let result = particle_swarm_with_callbacks(
        &mut problem,
        Some(array![[0.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        &PopulationFeasibilityOptions::default(),
        &mut PopulationCallbacks {
            velocity_sampling: Some(&mut velocity),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.final_population.unwrap()[0].point, array![1.0]);
    Ok(())
}

/// Explicit integer sweeps stay unprojected and cannot establish feasible threshold success off domain.
#[test]
fn integer_sweep_records_raw_rows_and_selects_a_feasible_integer() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![2.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| Ok((point[0] - 0.5).powi(2));
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let result = brute_force_sampling_with_callbacks(
        &mut problem,
        Some(array![[0.5], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &BruteForceOptions {
            batch_size: Some(1),
            objective_threshold: Some(0.0),
            ..Default::default()
        },
        &PopulationFeasibilityOptions::default(),
        &DirectSamplingOptions {
            outside_points: SamplingOutsidePolicy::Sweep,
        },
        &mut PopulationCallbacks::default(),
        None,
    )?;
    assert_eq!(result.point, Some(array![1.0]));
    assert_eq!(result.status, FeasiblePopulationStop::SamplesExhausted);
    assert_eq!(result.final_population.unwrap()[0].point, array![0.5]);
    Ok(())
}

/// Shared total budgets deny complete initialization and leave planned designs without evaluated evidence.
#[test]
fn shared_budget_denies_initial_population_before_any_callback() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(7) });
    let mut objective =
        |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("denied objective batch ran") };
    let mut residual = |_: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
        panic!("denied constraint batch ran")
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let mut options = DifferentialEvolutionOptions::default();
    options.population.population_size = 4;
    options.population.evaluation_ledger = Some(ledger.clone());
    let result = differential_evolution_with_domain(
        &mut problem,
        Some(array![[0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert_eq!(result.counts.total(), 0);
    assert!(!result.qualification_available);
    assert_eq!(result.point, Some(array![0.5]));
    assert_eq!(result.planned_initial_population.unwrap().nrows(), 4);
    assert!(ledger.exhausted());
    Ok(())
}

/// Overflowing finite Pareto objective spans produce the target's owned numerical error.
#[test]
fn pareto_rejects_an_unrepresentable_objective_span() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| {
        Ok(array![
            1e308 * (2.0 * point[0] - 1.0),
            1e308 * (1.0 - 2.0 * point[0])
        ])
    };
    let result = pareto_search(
        &mut objective,
        &bounds,
        Some(array![[0.0], [0.1], [0.2], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &ParetoSearchOptions {
            population_size: 4,
            max_iterations: 0,
            archive_size_limit: Some(3),
            front_tolerance: 0.0,
            ..Default::default()
        },
        None,
    );
    assert!(result.unwrap_err().to_string().contains("objective span"));
    Ok(())
}

/// Age replacement can admit rejection merits, then stop before another all-rejected parent selection.
#[test]
fn genetic_all_rejected_survivors_keep_the_earlier_finite_incumbent() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = |point: ArrayView1<'_, f64>| {
        Ok(if point[0] <= 0.2 {
            point[0]
        } else {
            f64::INFINITY
        })
    };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let mut options = GeneticAlgorithmOptions::default();
    options.population.invalid_objective = InvalidObjectivePolicy::PositiveInfinity;
    options.population.population_size = 2;
    options.population.max_iterations = 3;
    options.population.population_tolerance = None;
    options.crossover_rate = 0.0;
    options.mutation_rate = 1.0;
    options.maximum_population_age = 0;
    let mut mutation =
        |parents: ndarray::ArrayView2<'_, f64>, _: &DesignBox, _: &mut dyn RngCore| {
            Ok(parents.mapv(|value| value + 0.5))
        };
    let result = genetic_algorithm_with_callbacks(
        &mut problem,
        Some(array![[0.0], [0.2]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &PopulationFeasibilityOptions::default(),
        &mut PopulationCallbacks::default(),
        &mut GeneticOperators {
            mutation: Some(&mut mutation),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::NoFiniteCandidate);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.counts.objective, 4);
    assert_eq!(result.objective_value, Some(0.0));
    assert!(
        result
            .final_population
            .unwrap()
            .iter()
            .all(|row| row.objective_value == Some(f64::INFINITY))
    );
    Ok(())
}

/// Default direct batches use square-root size independently of threshold activation and report exact cap equality.
#[test]
fn direct_sampling_uses_square_root_batches_and_accepts_infinite_thresholds() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let points = Array2::from_shape_fn((9, 1), |(row, _)| row as f64 / 8.0);
    for threshold in [None, Some(f64::INFINITY)] {
        let result = brute_force_sampling(
            &mut |point: ArrayView1<'_, f64>| Ok(point[0]),
            &bounds,
            Some(points.view()),
            &mut ChaCha8Rng::seed_from_u64(1),
            &BruteForceOptions {
                max_evaluations: 9,
                objective_threshold: threshold,
                ..Default::default()
            },
            None,
        )?;
        let expected = if threshold.is_some() { 3 } else { 9 };
        assert_eq!(result.evaluations, expected);
        assert_eq!(result.history[0].evaluations, 3);
        assert_eq!(
            result.status,
            if threshold.is_some() {
                PopulationStop::ObjectiveThreshold
            } else {
                PopulationStop::MaxEvaluations
            }
        );
    }
    Ok(())
}
