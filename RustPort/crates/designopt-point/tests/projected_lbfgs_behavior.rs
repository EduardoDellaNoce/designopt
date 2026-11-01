//! Protect box stationarity, bounded probes, budgets, failure signals, and callback evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::PointBounds;
use designopt_point::{LimitedMemoryBfgsOptions, OptimizationStatus, limited_memory_bfgs};
use ndarray::{ArrayView1, array};

/// A small derivative at a large finite coordinate must not become a stationarity certificate.
#[test]
fn large_coordinate_rounding_does_not_erase_a_nonzero_gradient() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![2e16])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut gradient = |_x: ArrayView1<'_, f64>| Ok(array![1.0]);
    let result = limited_memory_bfgs(
        &mut objective,
        array![1e16].view(),
        &bounds,
        &Default::default(),
        Some(&mut gradient),
        None,
    )?;
    assert!(!result.success);
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert_eq!(result.projected_gradient_norm, Some(1.0));
    assert_eq!(result.counts.objective, 2);
    Ok(())
}

/// Reject negative secant curvature while preserving valid bounded descent and its diagnostics.
#[test]
fn negative_curvature_is_skipped_at_a_bounded_concave_minimum() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0], array![3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![-2.0 * x[0]]);
    let result = limited_memory_bfgs(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &Default::default(),
        Some(&mut gradient),
        None,
    )?;
    assert!(result.success && (result.feasible == Some(true)));
    assert_eq!(result.point, array![3.0]);
    assert!(
        result.history[0]
            .curvature
            .is_some_and(|curvature| curvature < 0.0)
    );
    assert!(!result.history[0].update_applied);
    assert_eq!(result.history[0].next_memory_size, 0);
    Ok(())
}

/// Recover from an oversized memory step on a smooth scalar with changing curvature.
#[test]
fn projected_gradient_restart_recovers_from_an_oversized_memory_step() -> Result<()> {
    let bounds = PointBounds::new(array![-10.0], array![10.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((1.0 + x[0].powi(2)).sqrt() - 1.0);
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![x[0] / (1.0 + x[0].powi(2)).sqrt()]);
    let options = LimitedMemoryBfgsOptions {
        max_iterations: 2,
        max_line_search_iterations: 1,
        ..Default::default()
    };
    let result = limited_memory_bfgs(
        &mut objective,
        array![2.0].view(),
        &bounds,
        &options,
        Some(&mut gradient),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    let restarted = &result.history[1];
    assert!(restarted.memory_reset && restarted.line_search.converged);
    assert!(
        !restarted
            .discarded_line_search
            .as_ref()
            .expect("restart search exists")
            .converged
    );
    assert!(restarted.objective_value < result.history[0].objective_value);
    assert!(result.point[0] > 0.0 && result.point[0] < 0.5);
    Ok(())
}

/// Solve an analytic quadratic with a boundary optimum and one fixed coordinate.
#[test]
fn analytic_bounded_quadratic_certifies_projected_stationarity() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, -1.0, 2.0], array![1.0, 2.0, 2.0])?;
    let mut actual_calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        actual_calls += 1;
        Ok((x[0] - 3.0).powi(2) + 3.0 * (x[1] + 0.5).powi(2))
    };
    let mut gradient =
        |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 3.0), 6.0 * (x[1] + 0.5), 80.0]);
    let result = limited_memory_bfgs(
        &mut objective,
        array![-1.0, 1.0, 2.0].view(),
        &bounds,
        &LimitedMemoryBfgsOptions::default(),
        Some(&mut gradient),
        None,
    )?;
    assert!(result.success && (result.feasible == Some(true)));
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!((result.point[0] - 1.0).abs() < 1e-8);
    assert!((result.point[1] + 0.5).abs() < 1e-6);
    assert_eq!(result.point[2], 2.0);
    assert!(
        result
            .projected_gradient_norm
            .is_some_and(|norm| norm <= 1e-6)
    );
    assert_eq!(result.counts.objective, actual_calls);
    assert!(result.history.iter().any(|record| record.update_applied));
    Ok(())
}

/// Keep numerical probes inside endpoints and skip objective work for fixed variables.
#[test]
fn numerical_gradient_respects_bounds_and_fixed_coordinates() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, 1.0], array![2.0, 1.0])?;
    let mut sampled = Vec::new();
    let mut objective = |x: ArrayView1<'_, f64>| {
        sampled.push(x.to_owned());
        assert!(x[0] >= 0.0 && x[0] <= 2.0 && x[1] == 1.0);
        Ok((x[0] - 0.75).powi(2))
    };
    let result = limited_memory_bfgs(
        &mut objective,
        array![0.0, 1.0].view(),
        &bounds,
        &LimitedMemoryBfgsOptions::default(),
        None,
        None,
    )?;
    assert!(result.success);
    assert!((result.point[0] - 0.75).abs() < 1e-6);
    assert_eq!(result.counts.objective, sampled.len());
    assert!(sampled[1][0] > 0.0 && sampled[2][0] > sampled[1][0]);
    Ok(())
}

/// Never cross an objective budget, including zero and an interrupted accepted-step gradient.
#[test]
fn budget_exhaustion_preserves_available_candidate_and_exact_counts() -> Result<()> {
    let bounds = PointBounds::new(array![-10.0], array![10.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(1.5 * x[0].powi(2))
    };
    let options = LimitedMemoryBfgsOptions {
        max_evaluations: Some(0),
        ..Default::default()
    };
    let empty = limited_memory_bfgs(
        &mut objective,
        array![2.0].view(),
        &bounds,
        &options,
        None,
        None,
    )?;
    assert_eq!(empty.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(empty.objective_value, None);
    assert_eq!(empty.projected_gradient_norm, None);
    assert_eq!(empty.counts.objective, 0);

    let options = LimitedMemoryBfgsOptions {
        max_evaluations: Some(5),
        ..Default::default()
    };
    let result = limited_memory_bfgs(
        &mut objective,
        array![2.0].view(),
        &bounds,
        &options,
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && (result.feasible == Some(true)));
    assert_eq!(result.counts.objective, 5);
    assert_eq!(calls, 5);
    assert!(result.objective_value.is_some_and(|value| value < 6.0));
    assert_eq!(result.projected_gradient_norm, None);
    assert_eq!(result.n_iterations, 1);
    assert!(result.history[0].line_search.converged);
    assert!(!result.history[0].update_applied);
    Ok(())
}

/// An oversized rejected search preserves its start and never reports convergence.
#[test]
fn failed_armijo_search_has_a_non_success_status() -> Result<()> {
    let bounds = PointBounds::new(array![-1000.0], array![1000.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(50.0 * x[0].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![100.0 * x[0]]);
    let options = LimitedMemoryBfgsOptions {
        max_line_search_iterations: 1,
        ..Default::default()
    };
    let result = limited_memory_bfgs(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &options,
        Some(&mut gradient),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    assert!(!result.success);
    assert_eq!(result.point, array![1.0]);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.history[0].curvature, None);
    assert!(!result.history[0].line_search.converged);
    Ok(())
}

/// Reject invalid settings and starting vectors before invoking a stateful objective.
#[test]
fn invalid_input_is_rejected_before_model_work() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![2.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(x[0].powi(2))
    };
    let options = LimitedMemoryBfgsOptions {
        memory_size: 0,
        ..Default::default()
    };
    let invalid = limited_memory_bfgs(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &options,
        None,
        None,
    );
    assert!(matches!(invalid, Err(DesignOptError::InvalidInput(_))));
    let invalid = limited_memory_bfgs(
        &mut objective,
        array![3.0].view(),
        &bounds,
        &Default::default(),
        None,
        None,
    );
    assert!(matches!(invalid, Err(DesignOptError::InvalidInput(_))));
    let invalid = limited_memory_bfgs(
        &mut objective,
        array![1.0, 1.0].view(),
        &bounds,
        &Default::default(),
        None,
        None,
    );
    assert!(matches!(invalid, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(calls, 0);
    let mut invalid_objective = |_x: ArrayView1<'_, f64>| Ok(f64::NAN);
    let invalid = limited_memory_bfgs(
        &mut invalid_objective,
        array![1.0].view(),
        &bounds,
        &Default::default(),
        None,
        None,
    );
    assert!(matches!(invalid, Err(DesignOptError::Evaluation(_))));
    let mut finite_objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut invalid_gradient = |_x: ArrayView1<'_, f64>| Ok(array![1.0, 2.0]);
    let invalid = limited_memory_bfgs(
        &mut finite_objective,
        array![1.0].view(),
        &bounds,
        &Default::default(),
        Some(&mut invalid_gradient),
        None,
    );
    assert!(matches!(invalid, Err(DesignOptError::Evaluation(_))));
    Ok(())
}

/// Keep callback work counts and requested stops independent of retained history.
#[test]
fn progress_callback_can_stop_without_retained_history() -> Result<()> {
    let bounds = PointBounds::new(array![-10.0], array![10.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(1.5 * x[0].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![3.0 * x[0]]);
    let options = LimitedMemoryBfgsOptions {
        retain_history: false,
        ..Default::default()
    };
    let mut observations = Vec::new();
    let mut progress = |record: &designopt_point::LimitedMemoryBfgsIteration| {
        observations.push((record.iteration, record.counts));
        true
    };
    let result = limited_memory_bfgs(
        &mut objective,
        array![2.0].view(),
        &bounds,
        &options,
        Some(&mut gradient),
        Some(&mut progress),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success);
    assert!(result.history.is_empty());
    assert_eq!(result.n_iterations, 1);
    assert_eq!(observations.len(), 1);
    assert_eq!(observations[0].1, result.counts);
    Ok(())
}
