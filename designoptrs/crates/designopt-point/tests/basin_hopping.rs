//! Verify basin hopping against deterministic endpoints and seeded invariants.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::EvaluationOptions;
use designopt_point::basin_hopping::{BasinHoppingIteration, BasinHoppingOptions, basin_hopping};
use designopt_point::benchmarks::rastrigin;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::population::ConstraintSelection;
use designopt_point::workflow::{GradientSolver, PointProblem, PointSolver, SolverDetails};
use designopt_point::{
    EvaluationBudget, LimitedMemoryBfgsOptions, OptimizationStatus, PointBounds,
};
use ndarray::{ArrayView1, Axis, array};
use serde_json::Value;

/// The outer score is reserved before the local gradient, even at an exact or zero cap.
#[test]
fn basin_hopping_reference() -> Result<()> {
    let vector: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G100-basin-hopping.json"
    ))
    .unwrap();
    for case in vector["cases"].as_array().unwrap() {
        let options = &case["options"];
        if let Some(error) = case["error"].as_str() {
            let controls = BasinHoppingOptions {
                target_acceptance_rate: options["target_acceptance_rate"].as_f64().unwrap(),
                ..Default::default()
            };
            assert!(controls.validate().unwrap_err().to_string().contains(error));
            continue;
        }
        let controls = BasinHoppingOptions {
            max_iterations: options["max_iterations"].as_u64().unwrap() as usize,
            max_evaluations: options["max_evaluations"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(x[0].powi(2))
        };
        let bounds = PointBounds::new(array![-1.0], array![1.0])?;
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
        let result = basin_hopping(&mut problem, &controls, None)?;
        assert_eq!(result.status.as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.feasible, case["feasible"].as_bool());
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(
            result.best_run_index,
            case["best_run_index"].as_u64().map(|n| n as usize)
        );
        assert!((result.point[0] - case["point"][0].as_f64().unwrap()).abs() < 1e-10);
        if let Some(value) = case["objective_value"].as_f64() {
            assert!((result.objective_value.unwrap() - value).abs() < 1e-10);
        } else {
            assert_eq!(result.objective_value, None);
        }
        assert_eq!(result.counts.objective, calls);
        let counts = serde_json::to_value(result.counts).unwrap();
        for (name, value) in case["counts"].as_object().unwrap() {
            assert_eq!(counts[name], *value, "{name}");
        }
        let statuses: Vec<_> = result
            .local_runs
            .iter()
            .map(|r| r.result.status.as_str())
            .collect();
        assert_eq!(
            serde_json::to_value(statuses).unwrap(),
            case["local_statuses"]
        );
    }
    Ok(())
}

/// Reaching the Rastrigin minimum retains stationarity only on the local solver.
#[test]
fn local_stationarity_is_not_global_success() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(rastrigin(x.insert_axis(Axis(0)))?[0]);
    let bounds = PointBounds::new(array![-5.12], array![5.12])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.8].view());
    let options = BasinHoppingOptions {
        max_iterations: 20,
        step_size: 2.0,
        seed: 3,
        ..Default::default()
    };
    let result = basin_hopping(&mut problem, &options, None)?;
    assert!(result.initial_objective_value.unwrap() > 0.1);
    assert!(result.objective_value.unwrap().abs() < 1e-10);
    assert!(!result.success);
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    let best = result.best_run().unwrap();
    assert_eq!(best.result.status, OptimizationStatus::Converged);
    let SolverDetails::LimitedMemoryBfgs(local) = &best.result.details else {
        panic!()
    };
    assert!(local.projected_gradient_norm.is_some());
    assert_eq!(result.counts.subproblems, result.local_runs.len());
    assert_eq!(
        result.counts.gradient,
        result
            .local_runs
            .iter()
            .map(|r| r.counts.gradient)
            .sum::<usize>()
    );
    Ok(())
}

fn evaluate_only() -> Box<PointSolver> {
    Box::new(PointSolver::LimitedMemoryBfgs(GradientSolver {
        options: LimitedMemoryBfgsOptions {
            max_iterations: 0,
            ..Default::default()
        },
        ..Default::default()
    }))
}

/// A warm uphill hop can change the current point while the best stays at the start.
#[test]
fn metropolis_and_step_adaptation() -> Result<()> {
    // The local objective decreases away from zero, but the outer merit increases.
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0].powi(2)], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    problem.constraints = Some(&mut constraints);
    let mut options = BasinHoppingOptions {
        local_solver: evaluate_only(),
        constraint_selection: ConstraintSelection::ScalarMerit,
        evaluation: EvaluationOptions {
            inequality_merit_weight: array![2.0],
            ..Default::default()
        },
        max_iterations: 2,
        step_size: 5.0,
        temperature: 10.0,
        adaptation_interval: 1,
        seed: 7,
        ..Default::default()
    };
    let warm = basin_hopping(&mut problem, &options, None)?;
    options.temperature = 0.0;
    let cold = basin_hopping(&mut problem, &options, None)?;
    let first = &warm.history[0];
    assert_eq!(
        warm.local_runs[1].result.objective_value,
        Some(-first.trial_objective_value)
    );
    assert!(first.accepted && first.objective_value > 0.0);
    assert_eq!(first.best_run_index, Some(0));
    assert_eq!(warm.best_run_index, Some(0));
    assert_eq!(warm.point, array![0.0]);
    assert_eq!(
        first.acceptance_probability,
        (-first.trial_objective_value / 10.0).exp()
    );
    assert!(warm.history[1].step_size > first.step_size);
    assert_eq!(warm.local_runs[1].start, cold.local_runs[1].start);
    assert!(
        warm.local_runs
            .iter()
            .all(|r| problem.bounds.contains(r.start.view()))
    );
    assert!(!cold.history[0].accepted);
    assert_eq!(cold.history[0].acceptance_probability, 0.0);
    assert!(cold.history[1].step_size < first.step_size);
    Ok(())
}

/// A rejected initial local endpoint has no score, witness or global claim.
#[test]
fn rejected_local_endpoint_has_no_outer_score() -> Result<()> {
    let mut objective = |_: ArrayView1<'_, f64>| Ok(1.0);
    let mut reject =
        |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![f64::INFINITY], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut reject, None, None)?.with_rejection();
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
    problem.constraints = Some(&mut constraints);
    let options = BasinHoppingOptions {
        local_solver: evaluate_only(),
        ..Default::default()
    };
    let result = basin_hopping(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::NoFiniteCandidate);
    assert!(!result.success && result.best_run().is_none());
    assert!(result.objective_value.is_none() && result.feasible.is_none());
    assert_eq!(result.counts.objective, 1);
    Ok(())
}

/// The accepted outer residual survives revisits to identical coordinates and history thinning.
#[test]
fn repeated_design_keeps_the_winning_constraint_observation() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut observations = [10.0, 3.0, 11.0, -1.0, 12.0, 2.0].into_iter();
    let mut residuals = |_: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![observations.next().unwrap()], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let bounds = PointBounds::new(array![0.0], array![0.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    problem.constraints = Some(&mut constraints);
    problem.evaluation_budget = EvaluationBudget { total: Some(12) };
    let options = BasinHoppingOptions {
        local_solver: evaluate_only(),
        retain_evaluations: true,
        history_limit: Some(1),
        ..Default::default()
    };
    let mut stop = |hop: &BasinHoppingIteration| hop.iteration == 2;
    let result = basin_hopping(&mut problem, &options, Some(&mut stop))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.history.len(), 1);
    assert!(!result.history[0].accepted);
    assert!(result.history[0].evaluation.is_some());
    assert_eq!(result.best_run_index, Some(1));
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.final_constraints.unwrap().inequality, array![-1.0]);
    assert_eq!(result.counts.constraints, 6);
    assert_eq!(result.counts.objective, 6);
    assert_eq!(result.history[0].counts, result.counts);
    Ok(())
}
