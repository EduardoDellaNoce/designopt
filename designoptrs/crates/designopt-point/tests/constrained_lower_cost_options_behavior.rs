//! Protect the cheaper derivative and merit-search options of constrained methods.
//!
//! Each option trades thoroughness for fewer model rows. Its default stays the thorough policy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedCallbacks, ConstrainedInnerResult,
    ConstrainedInnerSolver, ConstrainedOptimizationResult, ConstrainedOptions, ConstraintResiduals,
    ConstraintTolerances, CustomInnerResult, DifferenceScheme, NonlinearConstraints,
    PenaltyOptions, SequentialOptions, augmented_lagrangian, penalty_barrier,
    penalty_barrier_with_callbacks, sequential_quadratic_programming,
};
use designopt_point::line_search::{BacktrackingOptions, LineSearchOptions, LineSearchPhase};
use designopt_point::{Objective, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1};
use std::cell::Cell;

/// Return the target `1 + i/8` of coordinate `i` of the ball problem.
fn target(i: usize) -> f64 {
    1.0 + i as f64 / 8.0
}

/// Minimize the squared distance to `target` in eight coordinates inside the ball `x . x <= 2`.
///
/// The input is the sequential solver configuration. The output is the solver result.
/// The target lies outside the ball, so the optimum is its projection onto the sphere.
fn solve_ball_problem(options: &SequentialOptions) -> Result<ConstrainedOptimizationResult> {
    let n = 8;
    let bounds = PointBounds::new(Array1::from_elem(n, -5.0), Array1::from_elem(n, 5.0))?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        Ok(x.iter()
            .enumerate()
            .map(|(i, v)| (v - target(i)).powi(2))
            .sum())
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(Array1::from_vec(vec![x.dot(&x) - 2.0]), Array1::zeros(0))
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    sequential_quadratic_programming(
        &mut objective,
        Array1::zeros(n).view(),
        &bounds,
        &mut constraints,
        options,
        None,
    )
}

/// Return the largest coordinate error from the projection `target * sqrt(2) / |target|`.
fn optimum_error(point: &Array1<f64>) -> f64 {
    let norm = (0..point.len())
        .map(|i| target(i) * target(i))
        .sum::<f64>()
        .sqrt();
    point
        .iter()
        .enumerate()
        .map(|(i, v)| (v - target(i) * 2.0_f64.sqrt() / norm).abs())
        .fold(0.0, f64::max)
}

/// One-sided differences halve the iteration sweeps, and the central final check still certifies the optimum.
///
/// This protects against a one-sided option that changes the default stencil, that weakens the
/// final central stationarity evidence, or that does not reduce the derivative rows.
#[test]
fn one_sided_differences_reach_the_certified_optimum_with_fewer_rows() -> Result<()> {
    let central = SequentialOptions {
        use_bfgs: true,
        ..Default::default()
    };
    assert_eq!(central.common.difference_scheme, DifferenceScheme::Central);
    let one_sided = SequentialOptions {
        common: ConstrainedOptions {
            difference_scheme: DifferenceScheme::OneSided,
            gradient_step: 1.5e-8,
            jacobian_step: 1.5e-8,
            ..central.common.clone()
        },
        ..central.clone()
    };
    let reference = solve_ball_problem(&central)?;
    let cheaper = solve_ball_problem(&one_sided)?;
    for result in [&reference, &cheaper] {
        assert_eq!(
            result.status,
            OptimizationStatus::Converged,
            "{}",
            result.message
        );
        assert!(result.success && result.stationarity.is_some());
        assert!(optimum_error(&result.point) < 1e-5, "{:?}", result.point);
    }
    assert!(
        cheaper.counts.objective < reference.counts.objective,
        "one-sided rows {} must be fewer than central rows {}",
        cheaper.counts.objective,
        reference.counts.objective
    );
    Ok(())
}

/// Observation reuse answers the inner start request and a known inner endpoint from storage.
///
/// This protects against a reuse that changes the inner results, the design, or the status, or
/// that saves no model rows, in penalty and augmented-Lagrangian iterations.
#[test]
fn observation_reuse_keeps_the_result_with_fewer_model_rows() -> Result<()> {
    let bounds = PointBounds::new(Array1::from_elem(2, -3.0), Array1::from_elem(2, 3.0))?;
    let solve = |reuse: bool, augmented: bool| -> Result<ConstrainedOptimizationResult> {
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2));
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(
                Array1::from_vec(vec![x[0] - 0.5]),
                Array1::from_vec(vec![x[1] - 1.0]),
            )
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
        let start = Array1::zeros(2);
        if augmented {
            augmented_lagrangian(
                &mut objective,
                start.view(),
                &bounds,
                &mut constraints,
                &AugmentedLagrangianOptions {
                    reuse_observations: reuse,
                    ..Default::default()
                },
                None,
            )
        } else {
            penalty_barrier(
                &mut objective,
                start.view(),
                &bounds,
                &mut constraints,
                &PenaltyOptions {
                    common: ConstrainedOptions {
                        max_iterations: 8,
                        inner_solver: Some(ConstrainedInnerSolver::augmented_lagrangian_default()),
                        ..PenaltyOptions::default().common
                    },
                    reuse_observations: reuse,
                    ..Default::default()
                },
                None,
            )
        }
    };
    for augmented in [true, false] {
        let fresh = solve(false, augmented)?;
        let reused = solve(true, augmented)?;
        assert_eq!(reused.status, fresh.status, "augmented {augmented}");
        assert_eq!(reused.point, fresh.point);
        assert_eq!(reused.n_iterations, fresh.n_iterations);
        assert!(fresh.n_iterations > 0);
        // The inner merit rows still count the answered start request.
        assert_eq!(inner_merit_rows(&reused), inner_merit_rows(&fresh));
        assert!(
            reused.counts.objective < fresh.counts.objective
                && reused.counts.constraints < fresh.counts.constraints,
            "reused {:?}, fresh {:?}",
            reused.counts,
            fresh.counts
        );
    }
    Ok(())
}

/// Observation reuse answers the start request of a custom inner optimizer from the accepted observation.
///
/// The custom optimizer evaluates its initial point once and returns it. This protects against a
/// custom inner adapter that calls both models again at the accepted design, which spends physical
/// rows that the decided reuse saves, and against a reuse that changes the result.
#[test]
fn observation_reuse_answers_the_custom_inner_start_request() -> Result<()> {
    let bounds = PointBounds::new(Array1::from_elem(1, -2.0), Array1::from_elem(1, 2.0))?;
    // Return the result and the model calls of each start request of the custom optimizer.
    let solve = |reuse: bool| -> Result<(ConstrainedOptimizationResult, Vec<usize>)> {
        let model_calls = Cell::new(0_usize);
        let mut objective = |x: ArrayView1<'_, f64>| {
            model_calls.set(model_calls.get() + 1);
            Ok((x[0] - 2.0).powi(2))
        };
        let mut residuals = |x: ArrayView1<'_, f64>| {
            model_calls.set(model_calls.get() + 1);
            ConstraintResiduals::new(Array1::from_vec(vec![x[0] - 1.0]), Array1::zeros(0))
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut start_calls = Vec::new();
        let mut inner = |merit: &mut dyn Objective,
                         x: ArrayView1<'_, f64>,
                         _: &PointBounds,
                         _: Option<usize>| {
            let before = model_calls.get();
            merit.evaluate(x)?;
            start_calls.push(model_calls.get() - before);
            Ok(CustomInnerResult {
                point: x.to_owned(),
                status: OptimizationStatus::Converged,
                n_iterations: Some(0),
                message: String::new(),
            })
        };
        let result = penalty_barrier_with_callbacks(
            &mut objective,
            Array1::zeros(1).view(),
            &bounds,
            &mut constraints,
            &PenaltyOptions {
                common: ConstrainedOptions {
                    max_iterations: 3,
                    ..PenaltyOptions::default().common
                },
                reuse_observations: reuse,
                ..Default::default()
            },
            &mut ConstrainedCallbacks {
                inner_optimizer: Some(&mut inner),
                ..Default::default()
            },
            None,
        )?;
        Ok((result, start_calls))
    };
    let (fresh, fresh_calls) = solve(false)?;
    let (reused, reused_calls) = solve(true)?;
    assert_eq!(reused.status, fresh.status, "{}", reused.message);
    assert_eq!(reused.point, fresh.point);
    assert_eq!(reused.n_iterations, fresh.n_iterations);
    assert!(!fresh_calls.is_empty());
    // Without reuse, each start request calls the objective and the residual callback once.
    assert!(
        fresh_calls.iter().all(|&calls| calls == 2),
        "{fresh_calls:?}"
    );
    assert_eq!(reused_calls, vec![0; fresh_calls.len()]);
    assert!(reused.counts.objective < fresh.counts.objective);
    Ok(())
}

/// After a zero SQP step, the final stationarity check reuses the derivatives of the last sweep.
///
/// This protects against a final check that sweeps the same derivatives again at an unchanged
/// design, and against a reuse that loses the certified result.
#[test]
fn zero_step_final_check_reuses_the_last_derivatives() -> Result<()> {
    let bounds = PointBounds::new(Array1::zeros(1), Array1::from_elem(1, 3.0))?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(Array1::from_vec(vec![x[0] - 2.0]), Array1::zeros(0))
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = sequential_quadratic_programming(
        &mut objective,
        Array1::from_elem(1, 1.0).view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )?;
    assert_eq!(
        result.status,
        OptimizationStatus::Converged,
        "{}",
        result.message
    );
    assert!(result.success && result.stationarity.is_some());
    // One derivative sweep serves the iteration and the final check.
    assert_eq!(result.counts.gradient, 1);
    Ok(())
}

/// A bound-only SQP solve calls its empty residual callback once, at the start.
///
/// This protects against residual calls that each charge a constraint row of the budget, and
/// against a bound-only binding that skips the width check of its first call.
#[test]
fn bound_only_solve_checks_its_residual_callback_once() -> Result<()> {
    let bounds = PointBounds::new(Array1::from_elem(2, -2.0), Array1::from_elem(2, 2.0))?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.5).powi(2) + (x[1] + 0.25).powi(2));
    let mut calls = 0_usize;
    let mut residuals = |_: ArrayView1<'_, f64>| {
        calls += 1;
        ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0))
    };
    let mut constraints = NonlinearConstraints::bound_only(&mut residuals);
    let result = sequential_quadratic_programming(
        &mut objective,
        Array1::from_elem(2, 1.0).view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )?;
    assert!(result.success, "{}", result.message);
    assert!(optimum_distance(&result.point) < 1e-6, "{:?}", result.point);
    assert_eq!(result.counts.constraints, 1);
    assert_eq!(calls, 1);
    let mut rows = |_: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(Array1::from_vec(vec![-1.0]), Array1::zeros(0))
    };
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    assert!(
        sequential_quadratic_programming(
            &mut objective,
            Array1::from_elem(2, 1.0).view(),
            &bounds,
            &mut constraints,
            &SequentialOptions::default(),
            None,
        )
        .is_err()
    );
    Ok(())
}

/// Return the merit rows and the endpoint of each quasi-Newton inner solve in the history.
fn inner_merit_rows(result: &ConstrainedOptimizationResult) -> Vec<(usize, Array1<f64>)> {
    result
        .history
        .iter()
        .filter_map(|record| match record.inner_result.as_ref()? {
            ConstrainedInnerResult::QuasiNewton(inner) => {
                Some((inner.counts.objective, inner.point.clone()))
            }
            _ => None,
        })
        .collect()
}

/// Return the largest coordinate distance from the bound-only optimum `(0.5, -0.25)`.
fn optimum_distance(point: &Array1<f64>) -> f64 {
    (point[0] - 0.5).abs().max((point[1] + 0.25).abs())
}

/// Armijo backtracking replaces the golden-section merit search and needs fewer merit samples.
///
/// This protects against an Armijo option that the solver ignores, that changes the golden-section
/// default, or that loses the converged optimum.
#[test]
fn armijo_merit_search_reaches_the_optimum_with_backtracking_records() -> Result<()> {
    let golden = SequentialOptions {
        use_bfgs: true,
        ..Default::default()
    };
    assert!(matches!(
        golden.line_search_options,
        LineSearchOptions::GoldenSection(_)
    ));
    let armijo = SequentialOptions {
        line_search_options: LineSearchOptions::Armijo(BacktrackingOptions::default()),
        ..golden.clone()
    };
    let reference = solve_ball_problem(&golden)?;
    let backtracking = solve_ball_problem(&armijo)?;
    for result in [&reference, &backtracking] {
        assert_eq!(
            result.status,
            OptimizationStatus::Converged,
            "{}",
            result.message
        );
        assert!(optimum_error(&result.point) < 1e-5, "{:?}", result.point);
    }
    let phases: Vec<LineSearchPhase> = backtracking
        .history
        .iter()
        .filter_map(|record| record.sqp.as_ref()?.line_search.as_ref())
        .flat_map(|search| search.iterations.iter().map(|trial| trial.phase.clone()))
        .collect();
    assert!(!phases.is_empty());
    assert!(
        phases
            .iter()
            .all(|phase| *phase == LineSearchPhase::Backtracking)
    );
    assert!(
        backtracking.counts.objective < reference.counts.objective,
        "Armijo rows {} must be fewer than golden-section rows {}",
        backtracking.counts.objective,
        reference.counts.objective
    );
    Ok(())
}
