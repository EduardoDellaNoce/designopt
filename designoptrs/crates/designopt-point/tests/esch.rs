//! Check the evolutionary strategy with Cauchy distribution (ESCH) and its observation budget.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::accounting::{EvaluationBudget, EvaluationLedger};
use designopt_point::benchmarks::mixed_integer_linear;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::population::{
    EschIteration, EschOptions, FeasiblePopulationIteration, FeasiblePopulationStop,
    IntegerProjection, PopulationDetails, PopulationFeasibilityOptions, PopulationHistoryOptions,
    PopulationProblem, esch,
};
use designopt_point::{OptimizationStatus, RowBatchObjective};
use ndarray::{Array2, ArrayView1, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

fn details(step: &FeasiblePopulationIteration) -> &EschIteration {
    let Some(PopulationDetails::Esch(record)) = &step.details else {
        panic!("missing ESCH generation");
    };
    record
}

/// Identical parents isolate stable ties and exact budget stops from the random choices.
#[test]
fn esch_matches_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G147-esch.json")).unwrap();
    let bounds = DesignBox::new(array![-2.], array![2.])?;
    for case in data["cases"].as_array().unwrap() {
        let mut sphere = RowBatchObjective::new(|rows| Ok(rows.map_axis(Axis(1), |x| x.dot(&x))));
        let result = esch(
            &mut PopulationProblem::new(&mut sphere, &bounds),
            Some(array![[1.], [1.]].view()),
            &mut ChaCha8Rng::seed_from_u64(4),
            &EschOptions {
                population_size: 2,
                offspring_count: 3,
                mutation_count: Some(0),
                max_iterations: 1,
                max_evaluations: case["max_evaluations"].as_u64().unwrap() as usize,
                ..Default::default()
            },
            &Default::default(),
            &mut Default::default(),
            None,
        )?;
        assert_eq!(result.public_status().as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.counts.objective, case["rows"]);
        assert_eq!(result.counts.objective_batches, 1 + result.n_iterations);
        assert_eq!(
            json!(result.point.as_ref().unwrap().to_vec()),
            case["point"]
        );
        assert_eq!(result.objective_value, case["objective_value"].as_f64());
        assert_eq!(
            matches!(
                result.public_status(),
                OptimizationStatus::MaxIterations | OptimizationStatus::MaxEvaluations
            ),
            case["budget_exhausted"]
        );
        let survivors = result.history.last().map_or(&[][..], |step| {
            let record = details(step);
            assert_eq!(record.mutation_indices.dim(), (0, 2));
            assert_eq!(record.mutated.nrows(), result.counts.objective - 2);
            record.survivor_indices.as_slice()
        });
        assert_eq!(json!(survivors), case["survivors"]);
    }
    Ok(())
}

/// Replaying the operators must give the evaluated children and preserve the capacity minimum.
#[test]
fn integer_crossover_mutation_and_survival() -> Result<()> {
    let case = mixed_integer_linear()?;
    let bounds = case.problem.bounds.finite_box()?;
    let mut objective = |x: ArrayView1<'_, f64>| case.problem.objective(x);
    let mut residual = |x: ArrayView1<'_, f64>| case.problem.evaluate_constraints(x);
    let mut source =
        NonlinearConstraints::with_optional_tolerances(&mut residual, Some(array![0.]), None)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut source);
    problem.integer_variables = vec![0, 1];
    let result = esch(
        &mut problem,
        Some(array![[0.5, 0.1], [1.5, 3.8]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &EschOptions {
            population_size: 2,
            offspring_count: 32,
            mutation_count: Some(52),
            max_iterations: 8,
            ..Default::default()
        },
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    assert_eq!(result.point, Some(case.design));
    assert_eq!(result.objective_value, Some(case.value));
    assert!(result.feasible && !result.success);
    assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
    assert_eq!(
        details(&result.history[0]).starting_population,
        array![[0., 0.], [2., 4.]]
    );
    for step in &result.history {
        let record = details(step);
        let mut replay = Array2::from_shape_fn(record.offspring.dim(), |(i, j)| {
            let parent = usize::from(j >= record.crossover_points[i]);
            record.starting_population[(record.parent_indices[(i, parent)], j)]
        });
        assert_eq!(replay, record.offspring);
        for (pair, &value) in record
            .mutation_indices
            .outer_iter()
            .zip(&record.mutation_values)
        {
            replay[(pair[0], pair[1])] = value;
        }
        assert_eq!(record.mutated, replay);
        assert!(bounds.contains(replay.view())?.iter().all(|&inside| inside));
        assert!(replay.iter().all(|x| x.fract() == 0.));
        let combined: Vec<_> = record
            .starting_population
            .outer_iter()
            .chain(replay.outer_iter())
            .collect();
        let mut order: Vec<_> = (0..combined.len()).collect();
        let rank = |i: usize| {
            let row = combined[i];
            (
                (3. * row[0] + 2. * row[1] - 9.).max(0.),
                -1.25 * row[0] - row[1],
            )
        };
        order.sort_by(|&a, &b| rank(a).partial_cmp(&rank(b)).unwrap());
        assert_eq!(record.survivor_indices, order[..2]);
    }
    Ok(())
}

/// Truncation must avoid atoms at the bounds and leave a fixed integer coordinate untouched.
#[test]
fn initial_and_mutation_draws_follow_the_same_bounded_cauchy_law() -> Result<()> {
    let bounds = DesignBox::new(array![-5., 1.7], array![5., 2.4])?;
    let mut sphere = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let mut problem = PopulationProblem::new(&mut sphere, &bounds);
    problem.integer_variables = vec![1];
    let result = esch(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &EschOptions {
            population_size: 1024,
            offspring_count: 2,
            mutation_count: Some(1024),
            max_iterations: 1,
            ..Default::default()
        },
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    let record = details(&result.history[0]);
    assert!(record.mutation_indices.column(1).iter().all(|&j| j == 0));
    assert!(
        record
            .starting_population
            .column(1)
            .iter()
            .all(|&x| x == 2.)
    );
    let initial = record.starting_population.column(0).to_vec();
    for draws in [&initial, &record.mutation_values] {
        assert!(draws.iter().all(|x| x.abs() < 5.));
        let central = draws.iter().filter(|x| x.abs() < 1.).count() as f64 / draws.len() as f64;
        assert!((central - 1_f64.atan() / 5_f64.atan()).abs() < 0.06);
    }
    Ok(())
}

/// Shrinking a budget must keep the same evaluated prefix and mutation order.
#[test]
fn shortened_generation_preserves_seeded_trials() -> Result<()> {
    let bounds = DesignBox::new(array![-1., -2.], array![1., 2.])?;
    let run = |limit| {
        let mut sphere = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
        esch(
            &mut PopulationProblem::new(&mut sphere, &bounds),
            Some(array![[1., 0.]].view()),
            &mut ChaCha8Rng::seed_from_u64(4),
            &EschOptions {
                population_size: 3,
                offspring_count: 8,
                mutation_count: Some(24),
                max_evaluations: limit,
                ..Default::default()
            },
            &Default::default(),
            &mut Default::default(),
            Some(&mut |_| true),
        )
    };
    let (full, short) = (run(100)?, run(6)?);
    assert_eq!(short.status, FeasiblePopulationStop::Stopped);
    assert_eq!(short.counts.objective, 6);
    let (all, prefix) = (details(&full.history[0]), details(&short.history[0]));
    assert_eq!(prefix.mutated, all.mutated.select(Axis(0), &[0, 1, 2]));
    let keep: Vec<_> = (0..all.mutation_values.len())
        .filter(|&i| all.mutation_indices[(i, 0)] < 3)
        .collect();
    assert_eq!(
        prefix.mutation_indices,
        all.mutation_indices.select(Axis(0), &keep)
    );
    assert_eq!(
        prefix.mutation_values,
        keep.iter()
            .map(|&i| all.mutation_values[i])
            .collect::<Vec<_>>()
    );
    Ok(())
}

/// When coordinates repeat, the returned residual and decomposition must come from the winning row.
#[test]
fn partial_selection_keeps_the_accepted_observation() -> Result<()> {
    let bounds = DesignBox::new(array![0.], array![1.])?;
    let (mut value, mut excess) = (1., 1.);
    let mut objective = |_: ArrayView1<'_, f64>| {
        value -= 1.;
        Ok(value)
    };
    let mut residual = |_: ArrayView1<'_, f64>| {
        excess -= 1.;
        ConstraintResiduals::new(array![excess], array![])
    };
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut source);
    let mut seen = Vec::new();
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(15) });
    let result = esch(
        &mut problem,
        Some(array![[0.], [0.]].view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &EschOptions {
            population_size: 2,
            offspring_count: 3,
            mutation_count: Some(0),
            evaluation_ledger: Some(ledger.clone()),
            history: PopulationHistoryOptions {
                limit: Some(1),
                ..Default::default()
            },
            ..Default::default()
        },
        &PopulationFeasibilityOptions {
            retain_evaluations: true,
            ..Default::default()
        },
        &mut Default::default(),
        Some(&mut |record| {
            seen.push(record.iteration);
            false
        }),
    )?;
    assert_eq!(seen, [1, 2]);
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert_eq!(result.counts, ledger.counts());
    assert_eq!((result.counts.objective, result.counts.constraints), (7, 7));
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.objective_value, Some(-6.));
    assert_eq!(result.final_evaluation.unwrap().objective, -6.);
    assert_eq!(
        result.final_population.unwrap()[0].residuals.inequality,
        array![-6.]
    );
    Ok(())
}

/// Fixed boxes distinguish a denied start, exact exhaustion and a completed finite observation.
#[test]
fn fixed_integer_domain_requires_one_complete_observation() -> Result<()> {
    let bounds = DesignBox::new(array![1.7], array![2.4])?;
    let mut sphere = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let mut problem = PopulationProblem::new(&mut sphere, &bounds);
    problem.constraints = Some(&mut source);
    problem.integer_variables = vec![0];
    for (cap, expected) in [
        (1, OptimizationStatus::MaxEvaluations),
        (2, OptimizationStatus::MaxEvaluations),
        (3, OptimizationStatus::EvaluationsCompleted),
    ] {
        let result = esch(
            &mut problem,
            Some(array![[1.8]].view()),
            &mut ChaCha8Rng::seed_from_u64(6),
            &EschOptions {
                max_evaluations: cap,
                ..Default::default()
            },
            &Default::default(),
            &mut Default::default(),
            None,
        )?;
        assert_eq!(result.public_status(), expected);
        assert_eq!(result.qualification_available, cap >= 2);
        assert_eq!(result.counts.objective, usize::from(cap >= 2));
        assert_eq!(result.counts.constraints, result.counts.objective);
        assert_eq!(result.objective_value, (cap >= 2).then_some(4.));
        assert!(!result.success);
    }
    Ok(())
}

/// Invalid controls must fail before the initial population reaches an objective.
#[test]
fn invalid_search_controls_are_rejected() -> Result<()> {
    assert!(
        EschOptions {
            cauchy_scale: f64::INFINITY,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        EschOptions {
            population_size: 1,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        EschOptions {
            offspring_count: 0,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    let bounds = DesignBox::new(array![0.], array![2.])?;
    let mut unexpected = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected objective") };
    let mut problem = PopulationProblem::new(&mut unexpected, &bounds);
    problem.integer_variables = vec![0];
    let invalid = PopulationFeasibilityOptions {
        integer_projection: IntegerProjection::TiesAwayFromZero,
        ..Default::default()
    };
    assert!(matches!(
        esch(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(2),
            &Default::default(),
            &invalid,
            &mut Default::default(),
            None
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
    Ok(())
}
