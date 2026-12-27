//! Restart evidence of the covariance matrix adaptation evolution strategy (CMA-ES).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use designopt_point::workflow::{
    PointProblem, PointSolver, PopulationSolver, SolverDetails, SolverSelection, WorkflowOptions,
    solve,
};
use designopt_point::{EvaluationBudget, EvaluationLedger, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// A constant objective gives the same local stop in both implementations.
#[test]
fn restart_summaries_match_designoptpy() {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G069-cma-restarts.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(array![-1.], array![1.]).unwrap();
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { Ok(1.) };
    for case in reference["cases"].as_array().unwrap() {
        let input = &case["options"];
        let options = CovarianceMatrixAdaptationOptions {
            restarts: serde_json::from_value(input["restarts"].clone()).unwrap(),
            max_restarts: serde_json::from_value(input["max_restarts"].clone()).unwrap(),
            max_evaluations: serde_json::from_value(input["max_evaluations"].clone()).unwrap(),
            point_tolerance: input["point_tolerance"].as_f64().unwrap(),
            history: PopulationHistoryOptions {
                retain: false,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(options.restarts.as_str(), input["restarts"]);
        let plain = covariance_matrix_adaptation(
            &mut objective,
            &bounds,
            array![0.].view(),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            None,
        )
        .unwrap();
        let domain = covariance_matrix_adaptation_with_domain(
            &mut PopulationProblem::new(&mut objective, &bounds),
            array![0.].view(),
            &mut ChaCha8Rng::seed_from_u64(2),
            &options,
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap();
        assert_eq!(plain.public_status().as_str(), case["status"]);
        assert_eq!(plain.success, case["success"]);
        assert_eq!(plain.counts.objective, case["counts"]["objective"]);
        assert_eq!(domain.public_status(), plain.public_status());
        assert_eq!(domain.success, plain.success);
        assert_eq!(domain.counts.total(), plain.counts.total());
        assert!(plain.history.is_empty() && domain.history.is_empty());
        assert_eq!(domain.restart_summaries, plain.restart_summaries);
        let expected = case["restart_summaries"].as_array().unwrap();
        assert_eq!(plain.restart_summaries.len(), expected.len());
        for (run, row) in plain.restart_summaries.iter().zip(expected) {
            assert_eq!(run.regime.as_str(), row["regime"]);
            assert_eq!(run.population_size, row["population_size"]);
            assert_eq!(run.evaluations, row["evaluations"]);
            assert_eq!(run.n_iterations, row["n_iterations"]);
            assert_eq!(run.best_value, row["best_value"].as_f64());
            assert_eq!(run.status.as_str(), row["status"]);
            if run.regime == CmaRegime::Small {
                assert!((0.002..=0.2).contains(&run.initial_step_size));
            } else {
                assert_eq!(run.initial_step_size, 0.2);
            }
        }
    }
}

/// Small runs spend half the large budget each. A progress stop ends the entire search.
#[test]
fn small_limits_count_constraint_rows_but_exclude_previous_ledger_work() {
    let bounds = DesignBox::new(array![-1., 2.], array![1., 2.]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        assert!(x[0].abs() <= 1. && x[1] == 2.);
        Ok(x[0].powi(2))
    };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 0.).unwrap(),
    )
    .unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let ledger = EvaluationLedger::new(EvaluationBudget::default());
    ledger.reserve(3, 0).unwrap().begin_objective(3).unwrap();
    let options = CovarianceMatrixAdaptationOptions {
        restarts: CmaRestarts::Bipop,
        covariance: CovarianceMode::Diagonal,
        evaluation_ledger: Some(ledger),
        ..Default::default()
    };
    let mut converge = |state: &PopulationConvergenceState<'_>| Ok(state.iteration <= 2);
    let mut callbacks = PopulationCallbacks {
        convergence: Some(&mut converge),
        ..Default::default()
    };
    let result = covariance_matrix_adaptation_with_callbacks(
        &mut problem,
        array![0., 2.].view(),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        &PopulationFeasibilityOptions::default(),
        &mut callbacks,
        Some(&mut |record| record.iteration == 5),
    )
    .unwrap();
    assert_eq!(result.public_status(), OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, 5);
    assert!(!result.success && result.feasible);
    assert_eq!(result.objective_value, Some(0.));
    assert_eq!(result.counts.objective, 3 + 37);
    assert_eq!(result.counts.constraints, 37);
    let runs = &result.restart_summaries;
    assert_eq!(
        runs.iter().map(|run| run.evaluations).collect::<Vec<_>>(),
        [10, 16, 8, 8, 32]
    );
    assert!(runs[1].best_value.unwrap() > 0.);
    assert_eq!(runs[2].status, OptimizationStatus::MaxEvaluations);
    assert_eq!(runs[3].status, OptimizationStatus::MaxEvaluations);
    assert_eq!(runs[4].status, OptimizationStatus::Stopped);
}

/// A two-point lattice cannot fund a small generation through repeated observations.
#[test]
fn reuse_does_not_spend_restarts_on_empty_runs() {
    let bounds = DesignBox::new(array![0.], array![1.]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let options = CovarianceMatrixAdaptationOptions {
        restarts: CmaRestarts::Bipop,
        max_restarts: 3,
        point_tolerance: 1e20,
        objective_tolerance: 1.,
        ..Default::default()
    };
    let result = covariance_matrix_adaptation_with_domain(
        &mut problem,
        array![0.].view(),
        &mut ChaCha8Rng::seed_from_u64(2),
        &options,
        &PopulationFeasibilityOptions {
            reuse_equal_designs: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(result.n_iterations, 4);
    assert!(result.counts.objective <= 2);
    assert_eq!(result.counts.objective + result.reused_evaluations, 61);
    assert_eq!(result.restart_summaries.len(), 4);
}

/// The workflow phase ledger denies the third generation without losing earlier observations.
#[test]
fn solve_budget_covers_all_restarts() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0].powi(2)) };
    let bounds = PointBounds::new(array![-1.], array![1.]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.evaluation_budget = EvaluationBudget { total: Some(28) };
    let solver = PointSolver::CovarianceMatrixAdaptation(PopulationSolver {
        options: CovarianceMatrixAdaptationOptions {
            restarts: CmaRestarts::Ipop,
            point_tolerance: 10.,
            objective_tolerance: 1.,
            ..Default::default()
        },
        ..Default::default()
    });
    let result = solve(
        &mut problem,
        SolverSelection::Native(&solver),
        &WorkflowOptions::default(),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.counts.objective, 13);
    assert_eq!(result.objective_value, Some(0.));
    let SolverDetails::Population(details) = result.details else {
        panic!("missing population result")
    };
    assert_eq!(
        details
            .restart_summaries
            .iter()
            .map(|r| r.evaluations)
            .sum::<usize>(),
        13
    );
}
