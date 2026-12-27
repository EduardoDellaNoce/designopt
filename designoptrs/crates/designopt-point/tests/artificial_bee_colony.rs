//! Source choices, scout resets and observation evidence of artificial bee colony search.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::benchmarks::rastrigin;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, RowBatchConstraints,
};
use designopt_point::population::*;
use designopt_point::{EvaluationBudget, EvaluationLedger, OptimizationStatus, RowBatchObjective};
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// A fixed integer box has one design even when the caller provides no start.
#[test]
fn fixed_domain_and_invalid_controls_match_designoptpy() -> Result<()> {
    let vector: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G105-artificial-bee-colony.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(
        array![vector["lower"][0].as_f64().unwrap()],
        array![vector["upper"][0].as_f64().unwrap()],
    )?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables =
        serde_json::from_value(vector["integer_variables"].clone()).unwrap();
    let initial = Array2::zeros((vector["initial_design"].as_array().unwrap().len(), 1));
    for case in vector["cases"].as_array().unwrap() {
        let input = &case["options"];
        let mut options = ArtificialBeeColonyOptions::default();
        if let Some(message) = case["error"].as_str() {
            if let Some(size) = input["population_size"].as_u64() {
                options.population.population_size = size as usize;
            } else {
                options.limit = input["limit"].as_u64().map(|limit| limit as usize);
            }
            assert!(
                options
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains(message.split_whitespace().next().unwrap())
            );
            continue;
        }
        options.population.max_evaluations =
            input["max_evaluations"].as_u64().map(|cap| cap as usize);
        let result = artificial_bee_colony(
            &mut problem,
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            &Default::default(),
            &mut Default::default(),
            None,
        )?;
        assert_eq!(result.public_status().as_str(), case["status"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(result.point.unwrap()[0], case["point"][0]);
        assert_eq!(result.objective_value, case["objective_value"].as_f64());
        assert_eq!(result.qualification_available, result.counts.objective > 0);
    }
    Ok(())
}

/// Seeded searches repeat and reach the Rastrigin minimum without a convergence claim.
#[test]
fn seeded_colony_finds_rastrigin_minimum() -> Result<()> {
    let bounds = DesignBox::new(array![-5., -5.], array![5., 5.])?;
    let mut objective = RowBatchObjective::new(rastrigin);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let mut search = || {
        artificial_bee_colony(
            &mut problem,
            Some(array![[4., 4.]].view()),
            &mut ChaCha8Rng::seed_from_u64(3),
            &Default::default(),
            &Default::default(),
            &mut Default::default(),
            None,
        )
    };
    let result = search()?;
    assert_eq!(result.point, search()?.point);
    assert!(result.objective_value.unwrap() < 1e-8);
    assert!(!result.success);
    assert_eq!(result.public_status(), OptimizationStatus::MaxIterations);
    Ok(())
}

/// Plateau visits count separately and only one scout resets a counter.
#[test]
fn one_coordinate_trials_preserve_integer_bounds_and_count_every_visit() -> Result<()> {
    let bounds = DesignBox::new(array![0., 1., 0.], array![3., 1., 6.])?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        assert_eq!(x[1], 1.);
        assert_eq!(x[2].fract(), 0.);
        assert!((0.0..=3.0).contains(&x[0]) && (0.0..=6.0).contains(&x[2]));
        Ok(0.)
    };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![2];
    let mut options = ArtificialBeeColonyOptions {
        limit: Some(1),
        ..Default::default()
    };
    options.population.population_size = 4;
    options.population.history.stride = 4;
    options.population.history.limit = Some(1);
    let mut seen = Vec::new();
    let result = artificial_bee_colony(
        &mut problem,
        None,
        &mut ChaCha8Rng::seed_from_u64(8),
        &options,
        &Default::default(),
        &mut Default::default(),
        Some(&mut |record| {
            seen.push(record.iteration);
            record.iteration == 3
        }),
    )?;
    assert_eq!(seen, [1, 2, 3]);
    assert_eq!(result.public_status(), OptimizationStatus::Stopped);
    assert_eq!(result.counts.objective, 4 + 3 * (4 + 4 + 1));
    assert_eq!(result.history.len(), 1);
    let Some(PopulationDetails::ArtificialBeeColony(cycle)) = &result.history[0].details else {
        panic!("missing colony evidence");
    };
    assert_eq!(cycle.onlooker_probabilities, vec![0.25; 4]);
    assert!(
        !cycle
            .employed_accepted
            .iter()
            .chain(&cycle.onlooker_accepted)
            .any(|&kept| kept)
    );
    assert_eq!(cycle.failures.iter().filter(|&&n| n == 0).count(), 1);
    assert_eq!(cycle.failures[cycle.scout_source.unwrap()], 0);
    for i in 0..4 {
        for (trial, source) in [
            (cycle.employed_trials.row(i), i),
            (cycle.onlooker_trials.row(i), cycle.onlooker_sources[i]),
        ] {
            let start = cycle.starting_population.row(source);
            assert!(trial.iter().zip(start).filter(|(x, y)| x != y).count() <= 1);
        }
    }
    Ok(())
}

/// A rejected source cannot outrank a finite source by its smaller violation.
#[test]
fn finite_fitness_has_priority_over_an_unavailable_feasible_objective() -> Result<()> {
    let bounds = DesignBox::new(array![0.], array![1.])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(if x[0] == 0. { f64::INFINITY } else { -1. });
    let mut residuals = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.)?)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let mut options = ArtificialBeeColonyOptions::default();
    options.population.population_size = 2;
    options.population.max_iterations = 0;
    options.population.invalid_objective = InvalidObjectivePolicy::PositiveInfinity;
    let result = artificial_bee_colony(
        &mut problem,
        Some(array![[0.], [1.]].view()),
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    assert_eq!(result.point.unwrap(), array![1.]);
    assert_eq!(result.objective_value, Some(-1.));
    assert_eq!(result.constraint_violation, Some(1.));
    assert!(!result.feasible);
    Ok(())
}

/// A denied onlooker batch preserves the earlier constraint witness at an equal design.
#[test]
fn partial_cycle_preserves_the_employed_observation() -> Result<()> {
    let bounds = DesignBox::new(array![-1.], array![1.])?;
    let mut batches = 0;
    let mut objective = RowBatchObjective::new(|rows: ArrayView2<'_, f64>| {
        assert_eq!(rows.nrows(), 2);
        Ok(array![0., 1.])
    });
    let mut residuals = RowBatchConstraints::new(|rows: ArrayView2<'_, f64>| {
        assert_eq!(rows.nrows(), 2);
        batches += 1;
        Ok(vec![
            ConstraintResiduals::new(array![1.], array![])?,
            ConstraintResiduals::new(array![if batches == 2 { -0.5 } else { 1. }], array![])?,
        ])
    });
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.)?)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let mut options = ArtificialBeeColonyOptions::default();
    options.population.population_size = 2;
    options.population.evaluation_ledger =
        Some(EvaluationLedger::new(EvaluationBudget { total: Some(8) }));
    let result = artificial_bee_colony(
        &mut problem,
        Some(array![[0.], [0.]].view()),
        &mut ChaCha8Rng::seed_from_u64(8),
        &options,
        &PopulationFeasibilityOptions {
            retain_evaluations: true,
            ..Default::default()
        },
        &mut Default::default(),
        None,
    )?;
    assert_eq!(result.public_status(), OptimizationStatus::MaxEvaluations);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(batches, 2);
    assert_eq!((result.counts.objective, result.counts.constraints), (4, 4));
    assert!(result.feasible && !result.success);
    assert_eq!(result.objective_value, Some(1.));
    assert_eq!(
        result
            .final_evaluation
            .unwrap()
            .constraints
            .unwrap()
            .inequality,
        array![-0.5]
    );
    Ok(())
}

/// The only feasible source gets every visit, then the scout abandons it.
#[test]
fn scout_cannot_erase_the_best_observation() -> Result<()> {
    let bounds = DesignBox::new(array![0.], array![1.])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut residuals = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.)?)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let mut options = ArtificialBeeColonyOptions {
        limit: Some(3),
        ..Default::default()
    };
    options.population.population_size = 2;
    options.population.max_iterations = 1;
    let result = artificial_bee_colony(
        &mut problem,
        Some(array![[0.], [1.]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    let Some(PopulationDetails::ArtificialBeeColony(cycle)) = &result.history[0].details else {
        panic!("missing colony evidence");
    };
    assert_eq!(cycle.onlooker_probabilities, [1., 0.]);
    assert_eq!(cycle.scout_source, Some(0));
    assert!(
        result
            .final_population
            .unwrap()
            .iter()
            .all(|row| row.point[0] > 0.)
    );
    assert_eq!(result.point.unwrap(), array![0.]);
    assert!(result.feasible);
    Ok(())
}
