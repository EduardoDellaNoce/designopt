//! Protect recovery stop ordering and conservative publication of retained physical evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::*;
use designopt_point::{Objective, OptimizationStatus, PatternSearchOptions, PointBounds};
use ndarray::{Array2, ArrayView1, array};

/// A custom start that finds feasibility before failing at its own merit limit ends recovery.
#[test]
fn custom_recovery_stops_after_a_feasible_probe_despite_an_own_limit_error() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut inner = |scalar: &mut dyn Objective,
                     _x: ArrayView1<'_, f64>,
                     _bounds: &PointBounds,
                     _cap: Option<usize>|
     -> Result<CustomInnerResult> {
        scalar.evaluate(array![1.0].view())?;
        scalar.evaluate(array![0.9].view())?;
        Ok(CustomInnerResult {
            point: array![1.0],
            status: OptimizationStatus::Converged,
            n_iterations: None,
            message: String::new(),
        })
    };
    let result = feasible_start_with_callbacks(
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &FeasibleStartOptions {
            inner_solver: ConstrainedInnerSolver::PatternSearch(PatternSearchOptions {
                max_evaluations: Some(1),
                ..Default::default()
            }),
            random_restarts: 3,
            max_evaluations: Some(3),
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            inner_optimizer: Some(&mut inner),
            ..Default::default()
        },
    )?;
    assert_eq!(result.counts.subproblems, 1);
    assert_eq!(result.status, OptimizationStatus::ObjectiveThreshold);
    assert_eq!(result.counts.constraints, 2);
    assert_eq!(result.point, array![1.0]);
    assert!(result.success && result.feasible == Some(true));
    Ok(())
}

/// A fresh feasible verdict cannot erase an infeasible accepted physical witness.
#[test]
fn infeasible_custom_stop_and_fresh_feasible_verdict_agree() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let mut calls = 0usize;
    let mut residuals = |_x: ArrayView1<'_, f64>| {
        calls += 1;
        // Initial and candidate observations are infeasible; the final query is feasible.
        ConstraintResiduals::new(array![if calls >= 3 { -1.0 } else { 1.0 }], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut jacobian = |_x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[0.0]],
            equality: Array2::zeros((0, 1)),
        })
    };
    let mut always = |_: f64, _: f64, _: &ConstraintResiduals, _: usize, _: f64| true;
    let result = method_of_moving_asymptotes_with_callbacks(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &mut constraints,
        &MovingAsymptotesOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            convergence: Some(&mut always),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert_eq!(result.solver_status, OptimizationStatus::Infeasible);
    assert_eq!(result.feasible, Some(false));
    assert_eq!(calls, 3);
    assert_eq!(result.counts.constraints, 3);
    assert_eq!(result.final_constraints.unwrap().inequality, array![1.0]);
    assert!(!result.success);
    Ok(())
}
