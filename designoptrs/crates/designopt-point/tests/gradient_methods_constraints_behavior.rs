//! Protect the constraint routes of the local gradient methods: merit, counts, and final qualification.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::gradient_methods::{
    GradientCallbacks, GradientMethodHooks, GradientMethodOptions, GradientOptimizationResult,
    LocalOptions, QuasiNewtonOptions, gradient_method_with_constraints,
};
use designopt_point::line_search::{BacktrackingOptions, LineSearchOptions};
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

/// Minimize `(x - 2)^2` on `[-5, 5]` from `x = 0` subject to `x - limit <= 0`, and return the closure call counts.
fn run_merit(
    method: GradientMethodOptions,
    limit: f64,
    start: f64,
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
        &method,
        &mut objective,
        array![start].view(),
        &bounds,
        &mut constraints,
        evaluation,
        GradientCallbacks::default(),
        hooks,
    );
    (result, objective_calls.get(), constraint_calls.get())
}

/// A merit stationary point outside the constraint is reported infeasible, without success.
#[test]
fn merit_minimum_outside_the_constraint_is_reported_infeasible() {
    let (result, objective_calls, constraint_calls) = run_merit(
        GradientMethodOptions::SteepestDescent(LocalOptions::default()),
        1.0,
        0.0,
        &penalty(),
        GradientMethodHooks::default(),
    );
    let result = result.unwrap();
    // The merit `(x - 2)^2 + 2 max(0, x - 1)^2` has its minimum at `x = 4/3`, which violates `x <= 1` by `1/3`.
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
#[test]
fn inactive_constraint_converges_with_a_fresh_final_query() {
    let (result, objective_calls, constraint_calls) = run_merit(
        GradientMethodOptions::SteepestDescent(LocalOptions::default()),
        3.0,
        0.0,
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

/// Under a finite budget, the observed residuals of the returned design qualify it without a new constraint row.
#[test]
fn finite_budget_reuses_the_constraint_witness() {
    let options = LocalOptions {
        // The run never reaches this budget, so only the finite-budget rule removes the final query.
        max_evaluations: Some(10_000),
        ..Default::default()
    };
    let (result, _, _) = run_merit(
        GradientMethodOptions::SteepestDescent(options),
        3.0,
        0.0,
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
        GradientMethodOptions::SteepestDescent(denied),
        3.0,
        0.0,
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

/// Under a finite budget, a derivative probe at the returned design is constraint evidence too.
#[test]
fn probe_observations_at_the_returned_design_join_the_witness_check() {
    let calls_at_one = Cell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    // The probe and the accepted trial both observe `x = 1` with conflicting signs,
    // so a fresh query decides: `Infeasible`, as in DesignOptPy.
    let mut residuals = |x: ArrayView1<'_, f64>| {
        let value = if x[0] == 1.0 {
            calls_at_one.set(calls_at_one.get() + 1);
            if calls_at_one.get() == 2 { -1.0 } else { 1.0 }
        } else {
            -1.0
        };
        ConstraintResiduals::new(array![value], array![])
    };
    let bounds = PointBounds::new(array![-5.0], array![5.0]).expect("bounds");
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).expect("tolerances"),
    )
    .expect("constraints");
    let options = LocalOptions {
        max_evaluations: Some(100),
        gradient_step: 1.0.into(),
        line_search: LineSearchOptions::Armijo(BacktrackingOptions {
            initial_step: 0.5,
            ..Default::default()
        }),
        ..Default::default()
    };
    let result = gradient_method_with_constraints(
        &GradientMethodOptions::SteepestDescent(options),
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &EvaluationOptions::default(),
        GradientCallbacks::default(),
        GradientMethodHooks::default(),
    )
    .expect("run");
    assert_eq!(result.point, array![1.0], "{result:?}");
    assert_eq!(result.status, OptimizationStatus::Infeasible, "{result:?}");
    assert_eq!(result.solver_status, OptimizationStatus::Infeasible);
    assert!(!result.success);
    assert_eq!(result.feasible, Some(false));
    assert_eq!(result.constraint_violation, Some(1.0));
    assert_eq!((result.counts.objective, result.counts.constraints), (6, 7));
    assert_eq!(calls_at_one.get(), 3);
}

/// A method hook that does not belong to the method is an input error before any model call.
#[test]
fn method_hooks_must_match_the_method() {
    let mut hessian = |_: ArrayView1<'_, f64>| -> Result<Array2<f64>> { Ok(array![[2.0]]) };
    let (result, objective_calls, constraint_calls) = run_merit(
        GradientMethodOptions::SteepestDescent(LocalOptions::default()),
        1.0,
        0.0,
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
    let mut coefficient = |_: ArrayView1<'_, f64>,
                           _: ArrayView1<'_, f64>,
                           _: ArrayView1<'_, f64>|
     -> Result<f64> { Ok(0.0) };
    let (result, objective_calls, _) = run_merit(
        GradientMethodOptions::QuasiNewton(QuasiNewtonOptions::default()),
        1.0,
        0.0,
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

/// Barrier trials outside the interior are rejected trials, and a derivative probe there is an error.
#[test]
fn barrier_trials_outside_the_interior_are_rejected() {
    let barrier = EvaluationOptions {
        penalty_constant: 0.5,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    };
    let (result, _, _) = run_merit(
        GradientMethodOptions::SteepestDescent(LocalOptions::default()),
        1.0,
        0.0,
        &barrier,
        GradientMethodHooks::default(),
    );
    let result = result.unwrap();
    assert_eq!(result.status, OptimizationStatus::Converged, "{result:?}");
    assert_eq!(result.feasible, Some(true));
    assert!(
        // `(3 - sqrt(2)) / 2` is the zero of the merit derivative `2 (x - 2) + 0.5 / (1 - x)`.
        (result.point[0] - (3.0 - 2.0_f64.sqrt()) / 2.0).abs() <= 1e-5,
        "{result:?}"
    );
    let (outside, _, _) = run_merit(
        GradientMethodOptions::SteepestDescent(LocalOptions::default()),
        1.0,
        2.0,
        &barrier,
        GradientMethodHooks::default(),
    );
    assert!(
        matches!(outside, Err(DesignOptError::Evaluation(_))),
        "{outside:?}"
    );
}

/// Trust region rejects a `+inf` trial merit at any objective magnitude and contracts its radius.
#[test]
fn trust_region_rejects_infinite_trial_merits_at_any_objective_magnitude() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0], array![5.0])?;
    // Each trial moves one radius to the right; the trials at `x >= 0.5` have the merit `+inf` and are rejected.
    // The run ends at `0.46875` with `MaxIterations`, as in DesignOptPy.
    let mut objective = |x: ArrayView1<'_, f64>| Ok(1e120 - 1e119 * x[0]);
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let barrier = EvaluationOptions {
        penalty_constant: 0.5,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    };
    let mut gradient =
        |_: ArrayView1<'_, f64>| -> Result<ndarray::Array1<f64>> { Ok(array![-1e119]) };
    let mut hessian = |_: ArrayView1<'_, f64>| -> Result<Array2<f64>> { Ok(array![[0.0]]) };
    let result = trust_region_with_constraints(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &TrustRegionOptions {
            max_iterations: 8,
            ..Default::default()
        },
        &barrier,
        Some(&mut gradient),
        Some(&mut hessian),
        None,
        None,
    )?;
    assert_eq!(result.point, array![0.46875], "{result:?}");
    assert_eq!(
        result.status,
        OptimizationStatus::MaxIterations,
        "{result:?}"
    );
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.history.len(), 8);
    for record in &result.history {
        let outside = record.trial_point[0] >= 0.5;
        assert_eq!(record.step_accepted, !outside, "{record:?}");
        if outside {
            assert_eq!(record.trial_objective_value, Some(f64::INFINITY));
            assert_eq!(record.actual_reduction, Some(f64::NEG_INFINITY));
            assert_eq!(record.reduction_ratio, None);
        }
    }
    assert_eq!(
        (result.counts.objective, result.counts.constraints),
        (9, 10)
    );

    // The start `x = 1.5` has the merit `+inf`, so the first finite trial `0.5` is a decrease.
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut gradient = |x: ArrayView1<'_, f64>| -> Result<ndarray::Array1<f64>> {
        Ok(if x[0] < 1.0 {
            array![2.0 * (x[0] - 2.0) + 0.5 / (1.0 - x[0])]
        } else {
            array![1.0]
        })
    };
    let mut hessian = |x: ArrayView1<'_, f64>| -> Result<Array2<f64>> {
        Ok(if x[0] < 1.0 {
            array![[2.0 + 0.5 / (1.0 - x[0]).powi(2)]]
        } else {
            array![[0.0]]
        })
    };
    let barrier = EvaluationOptions {
        penalty_constant: 0.5,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    };
    let result = trust_region_with_constraints(
        &mut objective,
        array![1.5].view(),
        &bounds,
        &mut constraints,
        &TrustRegionOptions::default(),
        &barrier,
        Some(&mut gradient),
        Some(&mut hessian),
        None,
        None,
    )?;
    assert_eq!(result.initial_objective_value, Some(f64::INFINITY));
    assert_eq!(result.status, OptimizationStatus::Converged, "{result:?}");
    assert_eq!(result.n_iterations, 9);
    assert!(result.history[0].step_accepted);
    assert!(
        (result.point[0] - (3.0 - 2.0_f64.sqrt()) / 2.0).abs() <= 1e-6,
        "{result:?}"
    );
    Ok(())
}

/// Limited-memory BFGS and trust region also report the infeasible merit minimum without success.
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
