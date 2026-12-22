//! Protect bounded trust-region stationarity, negative curvature, rejected-model reuse, and hard budgets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::PointBounds;
use designopt_point::differentiation::FirstDerivativeStencil;
use designopt_point::trust_region::{CgStopReason, TrustRegionOptions, trust_region};
use ndarray::{ArrayView1, array};

/// Finite model values with an overflowing reduction ratio produce an explicit numerical stop.
#[test]
fn overflowing_model_agreement_does_not_become_an_iteration_limit() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(1e-150 * x[0] - 1e308 * x[0].powi(4));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![1e-150 - (1e308 * x[0].powi(3)) * 4.0]);
    let mut hessian = |x: ArrayView1<'_, f64>| Ok(array![[-(1e308 * x[0].powi(2)) * 12.0]]);
    let options = TrustRegionOptions {
        gradient_tolerance: 0.0,
        ..Default::default()
    };
    let result = trust_region(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &options,
        Some(&mut gradient),
        Some(&mut hessian),
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.history[0].reduction_ratio, None);
    assert_eq!(result.projected_gradient_norm, Some(1e-150));
    Ok(())
}

/// Solve a bounded quadratic with a fixed coordinate and follow negative curvature to a box face.
#[test]
fn trust_models_handle_active_bounds_fixed_coordinates_and_negative_curvature() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, -1.0, 2.0], array![1.0, 2.0, 2.0])?;
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok((x[0] - 3.0).powi(2) + 3.0 * (x[1] + 0.5).powi(2));
    let mut gradient =
        |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 3.0), 6.0 * (x[1] + 0.5), 80.0]);
    let mut hessian =
        |_x: ArrayView1<'_, f64>| Ok(array![[2.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 0.0]]);
    let result = trust_region(
        &mut objective,
        array![-1.0, 1.0, 2.0].view(),
        &bounds,
        &Default::default(),
        Some(&mut gradient),
        Some(&mut hessian),
        None,
        None,
    )?;
    assert!(
        result.success && (result.feasible == Some(true)),
        "{:?}: {} {:?}",
        result.status,
        result.message,
        result.point
    );
    assert!((result.point[0] - 1.0).abs() < 1e-8);
    assert!((result.point[1] + 0.5).abs() < 1e-6);
    assert_eq!(result.point[2], 2.0);

    let bounds = PointBounds::new(array![-3.0], array![3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![-2.0 * x[0]]);
    let mut hessian = |_x: ArrayView1<'_, f64>| Ok(array![[-2.0]]);
    let result = trust_region(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &Default::default(),
        Some(&mut gradient),
        Some(&mut hessian),
        None,
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![3.0]);
    assert_eq!(
        result.history[0].cg_stop_reason,
        CgStopReason::NegativeCurvature
    );
    Ok(())
}

/// A rejected quartic trial retains its design and reuses the same exact Hessian for the smaller trial.
#[test]
fn rejected_trials_reuse_model_derivatives_at_the_unchanged_design() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0], array![5.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0].powi(2) - 1.0).powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![4.0 * x[0] * (x[0].powi(2) - 1.0)]);
    let mut hessian_calls = 0;
    let mut hessian = |x: ArrayView1<'_, f64>| {
        hessian_calls += 1;
        Ok(array![[12.0 * x[0].powi(2) - 4.0]])
    };
    let options = TrustRegionOptions {
        max_iterations: 2,
        initial_radius: 4.0,
        maximum_radius: 4.0,
        ..Default::default()
    };
    let result = trust_region(
        &mut objective,
        array![0.1].view(),
        &bounds,
        &options,
        Some(&mut gradient),
        Some(&mut hessian),
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert!(!result.success);
    assert!(!result.history[0].step_accepted && result.history[1].step_accepted);
    assert_eq!(result.history[0].point, array![0.1]);
    assert_eq!(result.history[0].hessian, result.history[1].hessian);
    assert_eq!(result.counts.hessian, 1);
    assert_eq!(hessian_calls, 1);
    assert_eq!(result.counts.subproblems, 2);
    assert_eq!(result.counts.objective, 3);
    assert!(result.objective_value.is_some_and(|value| value < 0.1));
    Ok(())
}

/// Preserve an accepted endpoint when its numerical gradient cannot fit the remaining objective budget.
#[test]
fn trust_budget_stop_retains_the_accepted_candidate_without_a_certificate() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0], array![3.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(x[0].powi(2))
    };
    let mut hessian = |_x: ArrayView1<'_, f64>| Ok(array![[2.0]]);
    let options = TrustRegionOptions {
        max_evaluations: Some(4),
        ..Default::default()
    };
    let result = trust_region(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &options,
        None,
        Some(&mut hessian),
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && (result.feasible == Some(true)));
    assert_eq!(result.counts.objective, 4);
    assert_eq!(calls, 4);
    assert_eq!(result.projected_gradient_norm, None);
    assert!(result.history[0].step_accepted);
    assert!(result.objective_value.is_some_and(|value| value < 1e-10));
    Ok(())
}

/// A forward gradient stencil runs its own gradient sweep instead of the Hessian axial samples.
#[test]
fn forward_stencil_keeps_its_own_gradient_sweep() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + 2.0 * x[1].powi(2));
    let options = TrustRegionOptions {
        max_iterations: 1,
        gradient_step: 1e-4.into(),
        hessian_step: 1e-4.into(),
        gradient_stencil: FirstDerivativeStencil::Forward,
        retain_derivative_records: true,
        ..Default::default()
    };
    let result = trust_region(
        &mut objective,
        array![0.0, 1.0].view(),
        &bounds,
        &options,
        None,
        None,
        None,
        None,
    )?;
    let record = &result.history[0];
    assert_ne!(
        record.gradient_record.as_ref().unwrap().evaluation_points,
        record.hessian_record.as_ref().unwrap().evaluation_points
    );
    Ok(())
}
