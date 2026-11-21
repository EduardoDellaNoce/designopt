//! Protect the constraint routes of the local gradient methods: merit, counts, and final qualification.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::gradient_methods::{
    GradientCallbacks, GradientMethod, GradientMethodHooks, GradientOptimizationResult,
    LocalOptions, gradient_method_with_constraints,
};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::trust_region::{TrustRegionOptions, trust_region_with_constraints};
use designopt_point::{
    EvaluationOptions, LimitedMemoryBfgsOptions, OptimizationStatus, PointBounds,
    limited_memory_bfgs_with_constraints,
};
use ndarray::{Array2, ArrayView1, array};

/// Return the exterior penalty policy of every case: `penalty_constant = 0.5`, no other term.
fn penalty() -> EvaluationOptions {
    EvaluationOptions {
        penalty_constant: 0.5,
        ..Default::default()
    }
}

/// Minimize `(x - 2)^2` on `[-5, 5]` from `x = 0` subject to `x - limit <= 0` (tolerance `1e-6`).
///
/// The objective and constraint closures count their calls; the counts are returned beside the result.
fn run_merit(
    method: GradientMethod,
    limit: f64,
    start: f64,
    options: &LocalOptions,
    evaluation: &EvaluationOptions,
    hooks: GradientMethodHooks<'_>,
) -> (Result<GradientOptimizationResult>, usize, usize) {
    let objective_calls = Cell::new(0);
    let constraint_calls = Cell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| {
        objective_calls.set(objective_calls.get() + 1);
        Ok((x[0] - 2.0).powi(2))
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        constraint_calls.set(constraint_calls.get() + 1);
        ConstraintResiduals::new(array![x[0] - limit], array![])
    };
    let bounds = PointBounds::new(array![-5.0], array![5.0]).expect("bounds");
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).expect("tolerances"),
    )
    .expect("constraints");
    let result = gradient_method_with_constraints(
        method,
        &mut objective,
        array![start].view(),
        &bounds,
        &mut constraints,
        options,
        evaluation,
        GradientCallbacks::default(),
        hooks,
    );
    (result, objective_calls.get(), constraint_calls.get())
}

/// A merit stationary point outside the constraint is reported as infeasible, without success.
///
/// Fixture: steepest descent on `(x - 2)^2 + 2 max(0, x - 1)^2`, the merit of `x - 1 <= 0` with
/// `penalty_constant = 0.5`. Its minimum `x = 4/3` violates the constraint by `1/3`. Tolerances: the
/// point and the violation within `1e-5`. The counts equal the closure calls exactly.
///
/// Regression: a merit stationary point outside the constraints is reported as success.
#[test]
fn merit_minimum_outside_the_constraint_is_reported_infeasible() {
    let (result, objective_calls, constraint_calls) = run_merit(
        GradientMethod::SteepestDescent,
        1.0,
        0.0,
        &LocalOptions::default(),
        &penalty(),
        GradientMethodHooks::default(),
    );
    let result = result.unwrap();
    assert!((result.point[0] - 4.0 / 3.0).abs() <= 1e-5, "{result:?}");
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert_eq!(result.solver_status, OptimizationStatus::Infeasible);
    assert!(!result.success);
    assert_eq!(result.feasible, Some(false));
    let violation = result.constraint_violation.expect("violation");
    assert!((violation - 1.0 / 3.0).abs() <= 1e-5, "{violation}");
    assert!((result.objective_value.unwrap() - 2.0 / 3.0).abs() <= 1e-5);
    assert_eq!(result.counts.objective, objective_calls);
    assert_eq!(result.counts.constraints, constraint_calls);
}

/// An inactive constraint converges, and an unlimited run spends one fresh final constraint query.
///
/// Fixture: steepest descent with `x - 3 <= 0`; the merit equals `(x - 2)^2` near the minimum `x = 2`.
/// Tolerance: the point within `1e-5`. Counts compare exactly: every merit row is one objective row
/// and one constraint row, and the final query adds one constraint row.
///
/// Regression: final qualification skipped, or constraint rows not counted.
#[test]
fn inactive_constraint_converges_with_a_fresh_final_query() {
    let (result, objective_calls, constraint_calls) = run_merit(
        GradientMethod::SteepestDescent,
        3.0,
        0.0,
        &LocalOptions::default(),
        &penalty(),
        GradientMethodHooks::default(),
    );
    let result = result.unwrap();
    assert!((result.point[0] - 2.0).abs() <= 1e-5, "{result:?}");
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!(result.success);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.constraint_violation, Some(0.0));
    assert_eq!(result.counts.constraints, result.counts.objective + 1);
    assert_eq!(result.counts.objective, objective_calls);
    assert_eq!(result.counts.constraints, constraint_calls);
    let last = result.history.last().expect("retained record");
    assert_eq!(last.counts.constraints, last.counts.objective);
}

/// Under a finite budget the observed residuals of the returned design qualify it without a row.
///
/// Fixture: the inactive case with `max_evaluations = Some(10_000)`, which the run never reaches, so
/// `counts.constraints == counts.objective`. A zero budget denies the initial evaluation: no design,
/// `feasible == None`, no violation, `MaxEvaluations`, and no callback.
///
/// Regression: an extra constraint row under a budget, or a verdict without evidence.
#[test]
fn finite_budget_reuses_the_constraint_witness() {
    let options = LocalOptions {
        max_evaluations: Some(10_000),
        ..Default::default()
    };
    let (result, _, _) = run_merit(
        GradientMethod::SteepestDescent,
        3.0,
        0.0,
        &options,
        &penalty(),
        GradientMethodHooks::default(),
    );
    let result = result.unwrap();
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.constraint_violation, Some(0.0));
    assert_eq!(result.counts.constraints, result.counts.objective);

    let denied = LocalOptions {
        max_evaluations: Some(0),
        ..Default::default()
    };
    let (result, objective_calls, constraint_calls) = run_merit(
        GradientMethod::SteepestDescent,
        3.0,
        0.0,
        &denied,
        &penalty(),
        GradientMethodHooks::default(),
    );
    let result = result.unwrap();
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.feasible, None);
    assert_eq!(result.constraint_violation, None);
    assert!(!result.success);
    assert_eq!((objective_calls, constraint_calls), (0, 0));
}

/// A method hook that does not belong to the method is an input error before any model call.
///
/// Fixture: a Hessian hook with steepest descent, and a conjugacy hook with quasi-Newton. The
/// closures count their calls, which stay zero.
///
/// Regression: a silently ignored hook.
#[test]
fn method_hooks_must_match_the_method() {
    let mut hessian = |_: ArrayView1<'_, f64>| -> Result<Array2<f64>> { Ok(array![[2.0]]) };
    let (result, objective_calls, constraint_calls) = run_merit(
        GradientMethod::SteepestDescent,
        1.0,
        0.0,
        &LocalOptions::default(),
        &penalty(),
        GradientMethodHooks {
            hessian: Some(&mut hessian),
            ..Default::default()
        },
    );
    assert!(
        matches!(result, Err(DesignOptError::InvalidInput(ref message)) if message.contains("modified-newton"))
    );
    assert_eq!((objective_calls, constraint_calls), (0, 0));
    let mut coefficient =
        |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| -> Result<f64> { Ok(0.0) };
    let (result, objective_calls, _) = run_merit(
        GradientMethod::QuasiNewton,
        1.0,
        0.0,
        &LocalOptions::default(),
        &penalty(),
        GradientMethodHooks {
            conjugacy_coefficient: Some(&mut coefficient),
            ..Default::default()
        },
    );
    assert!(
        matches!(result, Err(DesignOptError::InvalidInput(ref message)) if message.contains("conjugate-gradient"))
    );
    assert_eq!(objective_calls, 0);
}

/// Barrier trials outside the interior are rejected trials; a probe there is an error.
///
/// Fixture: `x - 1 <= 0` with `penalty_constant = 0.5` and the logarithmic barrier, so the merit
/// `(x - 2)^2 - 0.5 ln(1 - x)` is `+inf` at `x >= 1`. From `x = 0` the first trial lies outside the
/// interior; steepest descent still converges to the zero `(3 - sqrt(2))/2` of
/// `2 (x - 2) + 0.5 / (1 - x)` within `1e-5`, feasible. From `x = 2` the numerical gradient meets a
/// `+inf` merit, which is an `Evaluation` error.
///
/// Regression: an infinite trial merit ends the run with an error, or a probe at an infinite merit
/// gives a finite gradient.
#[test]
fn barrier_trials_outside_the_interior_are_rejected() {
    let barrier = EvaluationOptions {
        penalty_constant: 0.5,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    };
    let (result, _, _) = run_merit(
        GradientMethod::SteepestDescent,
        1.0,
        0.0,
        &LocalOptions::default(),
        &barrier,
        GradientMethodHooks::default(),
    );
    let result = result.unwrap();
    assert_eq!(result.status, OptimizationStatus::Converged, "{result:?}");
    assert_eq!(result.feasible, Some(true));
    assert!(
        (result.point[0] - (3.0 - 2.0_f64.sqrt()) / 2.0).abs() <= 1e-5,
        "{result:?}"
    );
    let (outside, _, _) = run_merit(
        GradientMethod::SteepestDescent,
        1.0,
        2.0,
        &LocalOptions::default(),
        &barrier,
        GradientMethodHooks::default(),
    );
    assert!(
        matches!(outside, Err(DesignOptError::Evaluation(_))),
        "{outside:?}"
    );
}

/// Limited-memory BFGS and trust region qualify their merit minimum as well.
///
/// Fixture: the infeasible penalty problem of `merit_minimum_outside_the_constraint_is_reported_infeasible`
/// (`x - 1 <= 0`, minimum `x = 4/3`). Both methods report `Infeasible` without success and the
/// violation `1/3` within `1e-5`.
///
/// Regression: the family entry points skip qualification.
#[test]
fn family_entry_points_report_the_infeasible_merit_minimum() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0], array![5.0])?;
    for trust in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let (status, success, violation, point) = if trust {
            let result = trust_region_with_constraints(
                &mut objective,
                array![0.0].view(),
                &bounds,
                &mut constraints,
                &TrustRegionOptions::default(),
                &penalty(),
                None,
                None,
                None,
            )?;
            (
                result.status,
                result.success,
                result.constraint_violation,
                result.point,
            )
        } else {
            let result = limited_memory_bfgs_with_constraints(
                &mut objective,
                array![0.0].view(),
                &bounds,
                &mut constraints,
                &LimitedMemoryBfgsOptions::default(),
                &penalty(),
                None,
                None,
            )?;
            (
                result.status,
                result.success,
                result.constraint_violation,
                result.point,
            )
        };
        assert_eq!(status, OptimizationStatus::Infeasible, "trust {trust}");
        assert!(!success);
        assert!(
            (violation.expect("violation") - 1.0 / 3.0).abs() <= 1e-5,
            "trust {trust}: {point}"
        );
    }
    Ok(())
}
