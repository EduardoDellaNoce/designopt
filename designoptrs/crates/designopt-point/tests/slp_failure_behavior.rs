//! Retain failed elastic linear programs without reporting their limits as sequential linear programming (SLP) budgets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::*;
use designopt_point::programming::{LinearProgram, SimplexOptions, solve_linear_program};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

/// Merit, restoration, and reweighted LP failures retain their own status and the accepted initial observation.
#[test]
fn failed_elastic_models_report_numerical_error_with_original_evidence() -> Result<()> {
    for (failure_at, inner_status) in [
        (1, OptimizationStatus::MaxIterations),
        (1, OptimizationStatus::MaxEvaluations),
        (1, OptimizationStatus::Infeasible),
        (1, OptimizationStatus::Unbounded),
        (2, OptimizationStatus::MaxIterations),
        (3, OptimizationStatus::MaxIterations),
    ] {
        let bounds = PointBounds::new(array![-2.0], array![2.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(100.0 * x[0]);
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0 - x[0]], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut solver_calls = 0;
        let mut fail = |program: &LinearProgram, options: &SimplexOptions| {
            solver_calls += 1;
            let mut inner = solve_linear_program(program, options)?;
            assert!(inner.success, "The elastic fixture must have an optimum.");
            if solver_calls == failure_at {
                inner.status = inner_status;
                inner.success = false;
                inner.message = "Elastic fixture failure.".into();
            }
            Ok(inner)
        };
        let result = sequential_linear_programming_with_callbacks(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &SequentialOptions::default(),
            &mut ConstrainedCallbacks {
                linear_solver: Some(&mut fail),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::NumericalError);
        assert_eq!(result.solver_status, OptimizationStatus::NumericalError);
        assert!(!result.success && !result.converged && !result.budget_exhausted);
        assert_eq!(result.n_iterations, 0);
        assert!(result.history.is_empty());
        assert_eq!(result.point, array![0.0]);
        assert_eq!(result.objective_value, Some(0.0));
        assert_eq!(result.feasible, Some(false));
        assert_eq!(
            result.final_constraints.as_ref().unwrap().inequality,
            array![1.0]
        );
        assert_eq!(result.counts.subproblems, failure_at);
        assert_eq!(solver_calls, failure_at);
        let failure = result.subproblem_failure.as_ref().unwrap();
        assert_eq!(failure.status, inner_status);
        assert_eq!(failure.message, "Elastic fixture failure.");
        assert!(result.message.contains("iteration 1"));
        assert!(result.message.contains(inner_status.as_str()));
        assert!(result.message.contains(&failure.message));
    }
    Ok(())
}

/// A failed next LP preserves a completed physical step and its history under an active outer row budget.
#[test]
fn failed_elastic_model_keeps_the_last_accepted_step_and_remaining_budget() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 10.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = SequentialOptions {
        common: ConstrainedOptions {
            max_evaluations: Some(100),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut solver_calls = 0;
    let mut fail_second = |program: &LinearProgram, options: &SimplexOptions| {
        solver_calls += 1;
        let mut inner = solve_linear_program(program, options)?;
        assert!(inner.success, "The elastic fixture must have an optimum.");
        if solver_calls == 2 {
            inner.status = OptimizationStatus::MaxIterations;
            inner.success = false;
            inner.message = "Second elastic solve reached its own pivot limit.".into();
        }
        Ok(inner)
    };
    let result = sequential_linear_programming_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            linear_solver: Some(&mut fail_second),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.solver_status, OptimizationStatus::NumericalError);
    assert!(!result.success && !result.converged && !result.budget_exhausted);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.history.len(), 1);
    assert!(result.point[0] > 0.0);
    let accepted = &result.history[0];
    assert_eq!(result.point, accepted.point);
    assert_eq!(result.objective_value, Some(accepted.objective_value));
    assert_eq!(
        result.final_constraints.as_ref().unwrap().inequality,
        accepted.constraints.inequality
    );
    assert_eq!(result.feasible, Some(true));
    assert!(result.final_checked);
    let witness = result.observation_witness.as_ref().unwrap();
    assert_eq!(witness.point, accepted.point);
    assert_eq!(witness.objective_value, Some(accepted.objective_value));
    assert_eq!(result.counts.subproblems, 2);
    assert_eq!(solver_calls, 2);
    assert_eq!(
        result.subproblem_failure.as_ref().unwrap().status,
        OptimizationStatus::MaxIterations
    );
    assert!(result.message.contains("iteration 2"));
    Ok(())
}

/// Default SLP converges when an elastic column keeps a rounding-level negative reduced cost.
#[test]
fn slp_solves_an_elastic_lp_whose_slope_rounds_above_the_penalty_weight() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] + x[1]);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] * x[0] + x[1] * x[1] - 2.0], array![x[0] - x[1]])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
    // The numerical objective gradient is slightly above the penalty weight one, so the first
    // elastic LP has a rounding-level negative reduced cost, which the finite elastic bounds limit.
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[2.0 * x[0], 2.0 * x[1]]],
            equality: array![[1.0, -1.0]],
        })
    };
    let result = sequential_linear_programming_with_callbacks(
        &mut objective,
        array![0.5, 0.5].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        &mut ConstrainedCallbacks {
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.subproblem_failure.is_none(), "{result:#?}");
    assert_eq!(result.status, OptimizationStatus::Converged, "{result:#?}");
    assert!(
        (result.point[0] + 1.0).abs() <= 1e-6 && (result.point[1] + 1.0).abs() <= 1e-6,
        "{result:#?}"
    );
    Ok(())
}

/// Default SLP converges when an elastic bound times the penalty weight would overflow.
#[test]
fn slp_solves_an_elastic_lp_whose_bounded_elastic_cost_would_overflow() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![1e300 * x[0]]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(0, 1, 1e-6)?)?;
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![-1.0]);
    let mut jacobian = |_: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: ndarray::Array2::zeros((0, 1)),
            equality: array![[1e300]],
        })
    };
    let options = SequentialOptions {
        // A bounded elastic column would have the scaled cost `1e10 * 2e300`, so these columns stay unbounded above.
        initial_penalty_weight: 1e10,
        ..Default::default()
    };
    let result = sequential_linear_programming_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.subproblem_failure.is_none(), "{result:#?}");
    assert_eq!(result.status, OptimizationStatus::Converged, "{result:#?}");
    assert_eq!(result.point, array![0.0]);
    Ok(())
}

/// Default SLP converges when its inner LP stops on two immaterial gains that fail the dual certificate.
#[test]
fn slp_converges_when_small_lp_gains_add_up_past_the_simplex_certificate() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2) + (x[1] - 0.3).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = sequential_linear_programming(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )?;
    assert!(result.subproblem_failure.is_none(), "{result:#?}");
    assert_eq!(result.status, OptimizationStatus::Converged, "{result:#?}");
    assert!(
        (result.point[0] - 0.3).abs() <= 1e-3 && (result.point[1] - 0.3).abs() <= 1e-3,
        "{result:#?}"
    );
    Ok(())
}
