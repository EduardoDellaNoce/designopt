//! Protect the cheaper derivative and merit-search options of constrained methods.
//!
//! Each option trades thoroughness for fewer model rows. Its default stays the thorough policy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::{
    ConstrainedOptimizationResult, ConstrainedOptions, ConstraintResiduals, ConstraintTolerances,
    DifferenceScheme, NonlinearConstraints, SequentialOptions, sequential_quadratic_programming,
};
use designopt_point::line_search::{BacktrackingOptions, LineSearchPhase};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1};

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
    assert!(golden.armijo_line_search.is_none());
    let armijo = SequentialOptions {
        armijo_line_search: Some(BacktrackingOptions::default()),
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
