//! Verify controlled random search trials, finite ranking and observation budgets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::RowBatchObjective;
use designopt_point::accounting::{EvaluationBudget, EvaluationLedger};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::{
    ControlledRandomSearchIteration, ControlledRandomSearchOptions, FeasiblePopulationIteration,
    FeasiblePopulationStop, PopulationDetails, PopulationFeasibilityOptions,
    PopulationHistoryOptions, PopulationProblem, controlled_random_search,
};
use ndarray::{Array2, ArrayView1, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Read the trial details that the default history keeps.
fn trials(step: &FeasiblePopulationIteration) -> &ControlledRandomSearchIteration {
    let Some(PopulationDetails::ControlledRandomSearch(details)) = &step.details else {
        panic!("missing controlled random search trials");
    };
    details
}

/// One possible simplex makes the reflection and budget stops independent of random draws.
#[test]
fn reflection_and_incomplete_steps_match_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G102-controlled-random-search.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let integer = |field: &str| case["options"][field].as_u64().unwrap() as usize;
        let options = ControlledRandomSearchOptions {
            population_size: Some(integer("population_size")),
            max_iterations: integer("max_iterations"),
            max_evaluations: integer("max_evaluations"),
            ..Default::default()
        };
        let bounds = DesignBox::new(
            array![case["lower"][0].as_f64().unwrap()],
            array![case["upper"][0].as_f64().unwrap()],
        )?;
        let initial = Array2::from_shape_fn((2, 1), |(i, j)| {
            case["initial_design"][i][j].as_f64().unwrap()
        });
        let mut sphere = RowBatchObjective::new(|rows| Ok(rows.map_axis(Axis(1), |x| x.dot(&x))));
        let outcome = controlled_random_search(
            &mut PopulationProblem::new(&mut sphere, &bounds),
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(4),
            &options,
            &Default::default(),
            &mut Default::default(),
            None,
        );
        if let Some(field) = case["error"].as_str() {
            assert!(
                matches!(outcome, Err(DesignOptError::InvalidInput(message)) if message.contains(field))
            );
            continue;
        }
        let result = outcome?;
        assert_eq!(result.public_status().as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(json!(result.point.unwrap().to_vec()), case["point"]);
        assert_eq!(result.objective_value, case["objective_value"].as_f64());
        assert_eq!(
            result.qualification_available,
            result.objective_value.is_some()
        );
        assert_eq!(result.history.len(), result.n_iterations);
        if let Some(first) = result.history.first() {
            let details = trials(first);
            assert_eq!(json!(details.simplex_indices), case["simplex_indices"]);
            assert_eq!(details.worst_index, case["worst_index"]);
            assert_eq!(json!([details.trials.row(0).to_vec()]), case["trials"]);
            assert_eq!(json!(details.trial_objectives), case["trial_objectives"]);
            assert_eq!(details.accepted, case["accepted"]);
            assert_eq!(result.counts.objective_batches, 2);
        }
    }
    Ok(())
}

/// The rejected reflection ties the worst, so a contracted step through the best replaces it.
#[test]
fn mutation_contracts_the_rejected_reflection() -> Result<()> {
    let bounds = DesignBox::new(array![-2.0], array![2.0])?;
    let mut sphere = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let result = controlled_random_search(
        &mut PopulationProblem::new(&mut sphere, &bounds),
        Some(array![[0.0], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(4),
        &ControlledRandomSearchOptions {
            population_size: Some(2),
            max_iterations: 1,
            ..Default::default()
        },
        &PopulationFeasibilityOptions {
            retain_evaluations: true,
            ..Default::default()
        },
        &mut Default::default(),
        None,
    )?;
    let details = trials(&result.history[0]);
    assert_eq!(details.trials[[0, 0]], -1.0);
    let mutation = details.trials[[1, 0]];
    assert!(mutation > 0.0 && mutation < 1.0);
    assert!(details.accepted);
    let member = &result.final_population.unwrap()[1];
    assert_eq!(member.point, array![mutation]);
    assert_eq!(
        member.evaluation.as_ref().unwrap().objective,
        mutation.powi(2)
    );
    Ok(())
}

/// A feasible but rejected objective cannot displace a finite observation with positive excess.
#[test]
fn finite_merit_precedes_rejected_observations() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(if x[0] == 1.0 { 1.0 } else { f64::INFINITY });
    let mut residual = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![1.0 - (x[0] - 1.0).abs()], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(7) });
    let result = controlled_random_search(
        &mut problem,
        Some(array![[0.0], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(7),
        &ControlledRandomSearchOptions {
            population_size: Some(2),
            evaluation_ledger: Some(ledger.clone()),
            ..Default::default()
        },
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::MaxTotalEvaluations);
    assert_eq!(result.point, Some(array![1.0]));
    assert_eq!(result.constraint_violation, Some(1.0));
    assert!(!result.success && !result.feasible);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.invalid_objectives, 2);
    assert_eq!(result.counts, ledger.counts());
    assert_eq!((result.counts.objective, result.counts.constraints), (3, 3));
    Ok(())
}

/// Repeated integer designs can give conflicting residuals. The accepted observation decides.
#[test]
fn repeated_design_keeps_the_accepted_constraint_witness() -> Result<()> {
    let bounds = DesignBox::new(array![-0.4], array![0.4])?;
    let mut calls = 0;
    let mut residual = |x: ArrayView1<'_, f64>| {
        calls += 1;
        assert_eq!(x[0], 0.0);
        ConstraintResiduals::new(array![if calls == 3 { -1.0 } else { 1.0 }], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    problem.integer_variables = vec![0];
    let mut seen = Vec::new();
    let result = controlled_random_search(
        &mut problem,
        Some(array![[0.1], [0.2]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &ControlledRandomSearchOptions {
            population_size: Some(2),
            max_evaluations: 14,
            history: PopulationHistoryOptions {
                limit: Some(1),
                ..Default::default()
            },
            ..Default::default()
        },
        &Default::default(),
        &mut Default::default(),
        Some(&mut |record| {
            seen.push(record.iteration);
            record.iteration == 3
        }),
    )?;
    assert_eq!(result.status, FeasiblePopulationStop::Stopped);
    assert_eq!(result.history.len(), 1);
    assert_eq!(seen, vec![1, 2, 3]);
    assert_eq!((result.counts.objective, result.counts.constraints), (7, 7));
    assert!(result.feasible && !result.success);
    assert_eq!(
        result.best_feasible.unwrap().residuals.inequality,
        array![-1.0]
    );
    Ok(())
}

/// A seeded run can reach the Hock-Schittkowski 5 minimum without certifying optimality.
#[test]
fn seeded_search_approaches_the_reference_minimum() -> Result<()> {
    let case = hock_schittkowski(5)?;
    let bounds = case.problem.bounds.finite_box()?;
    let mut objective = |x: ArrayView1<'_, f64>| case.problem.objective(x);
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let result = controlled_random_search(
        &mut problem,
        Some(case.problem.initial_design.view().insert_axis(Axis(0))),
        &mut ChaCha8Rng::seed_from_u64(3),
        &ControlledRandomSearchOptions {
            history: PopulationHistoryOptions {
                stride: 50,
                ..Default::default()
            },
            ..Default::default()
        },
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    assert_eq!(result.initial_population.unwrap().len(), 30);
    assert_eq!(result.status, FeasiblePopulationStop::MaxIterations);
    assert!(!result.success);
    assert!((result.objective_value.unwrap() - case.value).abs() < 1e-8);
    assert!(
        (&result.point.unwrap() - &case.design)
            .iter()
            .all(|d| d.abs() < 1e-4)
    );
    Ok(())
}
