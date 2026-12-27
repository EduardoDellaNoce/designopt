//! Protect distinct native local directions, stable stationarity, and objective-cap evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, GradientMethod, LocalOptions,
    ModifiedNewtonOptions, QuasiNewtonOptions, conjugate_gradient, modified_newton, quasi_newton,
    steepest_descent,
};
use designopt_point::{PointBounds, RowBatchObjective};
use ndarray::{ArrayView1, array};

/// All four distinct direction methods solve an anisotropic bounded quadratic with analytic derivatives.
#[test]
fn native_gradient_methods_solve_a_bounded_quadratic() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?;
    for method in [
        GradientMethod::SteepestDescent,
        GradientMethod::ConjugateGradient,
        GradientMethod::QuasiNewton,
        GradientMethod::ModifiedNewton,
    ] {
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok((x[0] + 0.5).powi(2) + 4.0 * (x[1] - 0.25).powi(2))
        };
        let mut gradient =
            |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] + 0.5), 8.0 * (x[1] - 0.25)]);
        let mut hessian = |_x: ArrayView1<'_, f64>| Ok(array![[2.0, 0.0], [0.0, 8.0]]);
        // The target scales tolerance by the initial gradient norm, which is 10 here.
        // Request a 1e-6 absolute gradient bound to retain the coordinate accuracy checks below.
        let options = LocalOptions {
            objective_tolerance: 1e-16,
            gradient_tolerance: 1e-7,
            max_iterations: 200,
            ..Default::default()
        };
        let callbacks = GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        };
        let initial = array![2.0, -1.0];
        let result = match method {
            GradientMethod::SteepestDescent => {
                steepest_descent(&mut objective, initial.view(), &bounds, &options, callbacks)?
            }
            GradientMethod::ConjugateGradient => conjugate_gradient(
                &mut objective,
                initial.view(),
                &bounds,
                &ConjugateGradientOptions {
                    local: options,
                    ..Default::default()
                },
                callbacks,
                None,
            )?,
            GradientMethod::QuasiNewton => quasi_newton(
                &mut objective,
                initial.view(),
                &bounds,
                &QuasiNewtonOptions {
                    local: options.clone(),
                    ..Default::default()
                },
                callbacks,
            )?,
            GradientMethod::ModifiedNewton => modified_newton(
                &mut objective,
                initial.view(),
                &bounds,
                &ModifiedNewtonOptions {
                    local: options.clone(),
                    ..Default::default()
                },
                callbacks,
                Some(&mut hessian),
            )?,
        };
        assert!(
            result.success && (result.feasible == Some(true)),
            "{method:?}: {:?}, {}, {:?}",
            result.status,
            result.message,
            result.projected_gradient_norm
        );
        assert!((result.point[0] + 0.5).abs() < 2e-6, "{method:?}");
        assert!((result.point[1] - 0.25).abs() < 2e-6, "{method:?}");
        assert_eq!(result.counts.objective, calls);
    }
    Ok(())
}

/// A requested progress stop cannot turn a remaining nonzero derivative into success.
#[test]
fn progress_stop_is_stalled_until_stationarity_is_verified() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].exp());
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![x[0].exp()]);
    let mut stop = |_state: &designopt_point::ConvergenceState<'_>| true;
    // A deliberately short golden-section bracket stops inside the nonstationary interval.
    let options = LocalOptions {
        line_search: designopt_point::line_search::LineSearchOptions::GoldenSection(
            designopt_point::line_search::GoldenSectionOptions {
                max_iterations: 1,
                initial_step: 1e-4,
                initial_step_relative_factor: 1e-4,
                ..Default::default()
            },
        ),
        ..Default::default()
    };
    let result = steepest_descent(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &options,
        GradientCallbacks {
            gradient: Some(&mut gradient),
            convergence: Some(&mut stop),
            ..Default::default()
        },
    )?;
    assert_eq!(result.status, OptimizationStatus::Stalled);
    assert!(!result.success);
    assert!(
        result
            .projected_gradient_norm
            .is_some_and(|norm| norm > 1e-6)
    );
    Ok(())
}

/// Interrupted bracketing retains its last accepted design and does not exceed the hard cap.
#[test]
fn local_line_search_budget_keeps_the_last_accepted_design() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0], array![3.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(x[0].powi(2))
    };
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let options = QuasiNewtonOptions {
        local: LocalOptions {
            max_evaluations: Some(2),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = quasi_newton(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &options,
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && (result.feasible == Some(true)));
    assert_eq!(result.counts.objective, 2);
    assert_eq!(calls, 2);
    assert_eq!(result.point, array![1.0]);
    assert_eq!(result.objective_value, Some(1.0));
    assert_eq!(result.projected_gradient_norm, Some(2.0));
    assert_eq!(result.n_iterations, 0);
    Ok(())
}

/// Every gradient method uses the stable mapping even when a unit-coordinate derivative rounds away.
#[test]
fn small_nonzero_derivative_does_not_pass_a_stricter_stationarity_tolerance() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(1e-17 * x[0]);
    let mut gradient = |_x: ArrayView1<'_, f64>| Ok(array![1e-17]);
    let options = LocalOptions {
        max_iterations: 1,
        max_evaluations: Some(1),
        gradient_tolerance: 1e-18,
        ..Default::default()
    };
    let result = steepest_descent(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &options,
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
    )?;
    assert!(!result.success);
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.projected_gradient_norm, Some(1e-17));
    Ok(())
}

/// A row-batch objective receives each finite-difference stencil of a gradient method in one call.
#[test]
fn row_batch_objective_receives_each_gradient_stencil_in_one_call() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0, -3.0, -3.0], array![3.0, 3.0, 3.0])?;
    let bowl =
        |x: ArrayView1<'_, f64>| (x[0] - 1.0).powi(2) + 2.0 * x[1].powi(2) + (x[2] + 0.5).powi(4);
    let mut scalar = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(bowl(x)) };
    let options = QuasiNewtonOptions::default();
    let expected = quasi_newton(
        &mut scalar,
        array![0.5, 0.5, 0.5].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )?;
    let mut rows = RowBatchObjective::new(|points: ndarray::ArrayView2<'_, f64>| {
        Ok(points
            .rows()
            .into_iter()
            .map(bowl)
            .collect::<ndarray::Array1<f64>>())
    });
    let result = quasi_newton(
        &mut rows,
        array![0.5, 0.5, 0.5].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )?;
    assert_eq!(result.point, expected.point);
    assert_eq!(result.counts.objective, expected.counts.objective);
    assert_eq!(result.counts.gradient, expected.counts.gradient);
    // One batch per stencil, against one batch per probe row for the scalar callback.
    assert!(result.counts.objective_batches < expected.counts.objective_batches);
    assert_eq!(expected.counts.objective_batches, expected.counts.objective);
    Ok(())
}
