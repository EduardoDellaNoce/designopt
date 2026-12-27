//! Protect local-method derivative sharing, stencil preflight, restart, and stationarity decisions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, DEFAULT_HESSIAN_STEP, finite_difference_gradient,
    finite_difference_gradient_and_hessian, finite_difference_hessian, projected_gradient_norm,
};
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, LocalOptions, ModifiedNewtonOptions,
    QuasiNewtonOptions, conjugate_gradient_with_line_search, modified_newton_with_line_search,
};
use designopt_point::least_squares::{GaussNewtonOptions, LeastSquaresOptions, gauss_newton};
use designopt_point::line_search::LineTrials;
use designopt_point::line_search::{
    BacktrackingOptions, backtracking_search, golden_section_search,
};
use designopt_point::{LineSearchResult, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

/// A complete explicit gradient stencil is denied before its first probe when only one row remains.
#[test]
fn denied_gradient_batch_retains_only_the_observed_center() -> Result<()> {
    let bounds = PointBounds::unbounded(1)?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(x[0].powi(2))
    };
    let result = designopt_point::limited_memory_bfgs(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &designopt_point::LimitedMemoryBfgsOptions {
            max_evaluations: Some(2),
            ..Default::default()
        },
        None,
        None,
    )?;
    assert_eq!(calls, 1);
    assert_eq!(result.counts.objective, 1);
    assert_eq!(result.counts.gradient, 0);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.point, array![1.0]);
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    Ok(())
}

/// Combined derivatives reuse axial probes and accept scalar/vector controls on extended bounds.
#[test]
fn combined_derivatives_share_known_center_and_bounded_probes() -> Result<()> {
    let bounds = PointBounds::new(
        array![0.0, f64::NEG_INFINITY],
        array![f64::INFINITY, f64::INFINITY],
    )?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        assert!(bounds.contains(x));
        Ok(x[0].powi(2) + 3.0 * x[1].powi(2))
    };
    let (gradient, hessian) = finite_difference_gradient_and_hessian(
        &mut objective,
        array![0.0, 1.0].view(),
        Some(&bounds),
        &CoordinateControl::PerCoordinate(array![1e-4, 2e-4]),
        &CoordinateControl::PerCoordinate(array![2.0, 1.0]),
        Some(3.0),
    )?;
    assert_eq!(calls, 8);
    assert!(
        gradient
            .iter()
            .zip(array![0.0, 6.0])
            .all(|(a, b)| (a - b).abs() < 1e-8)
    );
    assert!(
        hessian
            .iter()
            .zip(array![[2.0, 0.0], [0.0, 6.0]].iter())
            .all(|(a, b)| (a - b).abs() < 1e-6)
    );
    Ok(())
}

/// A representable tiny stencil works on a narrow interval, and distorted nominal probes fail before any callback.
#[test]
fn representable_tiny_stencils_work_and_distorted_stencils_preflight() -> Result<()> {
    let tiny = PointBounds::new(array![0.0], array![1e-160])?;
    let mut quadratic = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let hessian = finite_difference_hessian(
        &mut quadratic,
        array![0.0].view(),
        Some(&tiny),
        &DEFAULT_HESSIAN_STEP.into(),
        &1.0.into(),
        Some(0.0),
    )?;
    assert!((hessian[(0, 0)] - 2.0).abs() < 0.02);
    assert_eq!(
        projected_gradient_norm(array![5e-161].view(), array![1.0].view(), &tiny)?,
        1.0
    );
    let mut calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(0.0)
    };
    assert!(
        finite_difference_gradient(
            &mut objective,
            array![1.0].view(),
            None,
            &2e-16.into(),
            &1.0.into(),
            None,
        )
        .is_err()
    );
    assert_eq!(calls, 0);
    Ok(())
}

/// Armijo includes equality and estimates an omitted slope without repeating a known center.
#[test]
fn armijo_equality_and_unbounded_ray_keep_scalar_evidence() -> Result<()> {
    let mut constant = |_x: ArrayView1<'_, f64>| Ok(1e16);
    let result = backtracking_search(
        &mut constant,
        array![1e16].view(),
        array![-1.0].view(),
        f64::INFINITY,
        None,
        Some(-1.0),
        &BacktrackingOptions::default(),
        Some(1e16),
    )?;
    assert!(result.converged);
    let mut quadratic = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
    let golden = golden_section_search(
        &mut quadratic,
        array![0.0].view(),
        array![1.0].view(),
        f64::INFINITY,
        None,
        &Default::default(),
        Some(4.0),
    )?;
    assert!(golden.converged);
    assert!((golden.step_size - 2.0).abs() < 1e-6);
    let armijo = backtracking_search(
        &mut quadratic,
        array![0.0].view(),
        array![1.0].view(),
        4.0,
        None,
        None,
        &BacktrackingOptions::default(),
        Some(4.0),
    )?;
    assert!(armijo.converged && armijo.n_evaluations == 3);
    Ok(())
}

/// A changed active set restarts conjugacy using the projected gradient.
#[test]
fn conjugate_gradient_restarts_when_a_coordinate_becomes_blocked() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, -10.0], array![10.0, 10.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] + x[1].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![1.0, 2.0 * x[1]]);
    let mut coefficient =
        |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| Ok(2.0);
    let mut searches = 0;
    let mut search =
        |_scalar: &mut dyn LineTrials, _x: ArrayView1<'_, f64>, d: ArrayView1<'_, f64>, _: f64| {
            searches += 1;
            if searches == 2 {
                assert_eq!(d, array![0.0, 2.0].view());
            }
            Ok(LineSearchResult {
                step_size: if searches == 1 { 1.0 } else { 0.0 },
                converged: searches == 1,
                n_trials: 0,
                iterations: Vec::new(),
                ..Default::default()
            })
        };
    let result = conjugate_gradient_with_line_search(
        &mut objective,
        array![1.0, 1.0].view(),
        &bounds,
        &ConjugateGradientOptions {
            local: LocalOptions {
                objective_tolerance: 0.0,
                ..Default::default()
            },
            ..Default::default()
        },
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        Some(&mut coefficient),
        &mut search,
    )?;
    assert_eq!(result.history.len(), 2);
    assert_eq!(result.history[1].conjugacy_coefficient, Some(2.0));
    assert_eq!(result.history[1].effective_coefficient, Some(0.0));
    assert!(result.history[1].restarted);
    Ok(())
}

/// Newton records the shift of an indefinite reduced Hessian before a progress-callback stop ends the run.
#[test]
fn shifted_newton_records_its_shift_before_a_requested_stop() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2));
    let mut gradient_calls = 0;
    let mut gradient = |x: ArrayView1<'_, f64>| {
        gradient_calls += 1;
        Ok(array![-2.0 * x[0]])
    };
    let mut hessian = |_x: ArrayView1<'_, f64>| Ok(array![[-2.0]]);
    let mut search = |_scalar: &mut dyn LineTrials,
                      _x: ArrayView1<'_, f64>,
                      _: ArrayView1<'_, f64>,
                      maximum: f64| {
        Ok(LineSearchResult {
            step_size: maximum,
            converged: true,
            n_trials: 0,
            iterations: Vec::new(),
            ..Default::default()
        })
    };
    let mut stop = |_: &designopt_point::gradient_methods::GradientIteration| true;
    let result = modified_newton_with_line_search(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &ModifiedNewtonOptions::default(),
        GradientCallbacks {
            gradient: Some(&mut gradient),
            progress: Some(&mut stop),
            ..Default::default()
        },
        Some(&mut hessian),
        &mut search,
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.point, array![1.0]);
    assert_eq!(gradient_calls, 1);
    assert!((result.history[0].hessian_shift.unwrap() - 2.001).abs() < 1e-14);
    Ok(())
}

/// Gauss-Newton fits finite bounds and needs a permitted pass to certify the accepted endpoint.
#[test]
fn bounded_residual_stationarity_requires_an_allowed_verification_pass() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    for maximum in [1, 2] {
        let mut residual = |x: ArrayView1<'_, f64>| {
            assert!(bounds.contains(x));
            Ok(array![x[0] - 2.0])
        };
        let mut jacobian = |_x: ArrayView1<'_, f64>| Ok(array![[1.0]]);
        let result = gauss_newton(
            &mut residual,
            array![0.0].view(),
            Some(&bounds),
            &GaussNewtonOptions {
                common: LeastSquaresOptions {
                    max_iterations: maximum,
                    ..Default::default()
                },
                ..Default::default()
            },
            Some(&mut jacobian),
            None,
        )?;
        assert_eq!(result.point, array![1.0]);
        assert_eq!(result.n_iterations, 1);
        assert_eq!(
            result.status,
            if maximum == 1 {
                OptimizationStatus::MaxIterations
            } else {
                OptimizationStatus::Converged
            }
        );
        assert_eq!(result.counts.gradient, maximum);
    }
    Ok(())
}

/// The active inverse block must be eliminated before forming the free quasi-Newton step.
#[test]
fn quasi_newton_uses_the_free_hessian_model_after_a_bound_becomes_active() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, -10.0], array![10.0, 10.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) + x[0] * x[1] + x[1].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0] + x[1], x[0] + 2.0 * x[1]]);
    let mut searches = 0;
    let mut search =
        |_scalar: &mut dyn LineTrials, _x: ArrayView1<'_, f64>, d: ArrayView1<'_, f64>, _: f64| {
            searches += 1;
            if searches == 2 {
                assert_eq!(d[0], 0.0);
                // After s=(-1,-1.25), y=(-3.25,-3.5), the direct BFGS B_11 is 4994/2501.
                assert!((d[1] + 7503.0 / 9988.0).abs() < 1e-12);
            }
            Ok(LineSearchResult {
                step_size: if searches == 1 { 0.25 } else { 0.0 },
                converged: searches == 1,
                n_trials: 0,
                iterations: Vec::new(),
                ..Default::default()
            })
        };
    let result = designopt_point::gradient_methods::quasi_newton_with_line_search(
        &mut objective,
        array![1.0, 2.0].view(),
        &bounds,
        &QuasiNewtonOptions {
            local: LocalOptions {
                objective_tolerance: 0.0,
                ..Default::default()
            },
            ..Default::default()
        },
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        &mut search,
    )?;
    assert_eq!(searches, 2);
    assert_eq!(result.point, array![0.0, 0.75]);
    Ok(())
}

/// Initial-gradient scaling changes the stationarity threshold while retaining the reported gradient units.
#[test]
fn relative_stationarity_uses_the_initial_gradient_scale() -> Result<()> {
    let bounds = PointBounds::unbounded(1)?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(500.0 * x[0].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![1000.0 * x[0]]);
    let mut search =
        |_scalar: &mut dyn LineTrials, _: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: f64| {
            Ok(LineSearchResult {
                step_size: 0.0009995,
                converged: true,
                n_trials: 0,
                iterations: Vec::new(),
                ..Default::default()
            })
        };
    let result = designopt_point::gradient_methods::steepest_descent_with_line_search(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &LocalOptions {
            gradient_tolerance: 1e-3,
            objective_tolerance: 0.0,
            ..Default::default()
        },
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        &mut search,
    )?;
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!(
        result
            .projected_gradient_norm
            .is_some_and(|norm| (norm - 0.5).abs() < 1e-10)
    );
    assert_eq!(result.n_iterations, 1);
    Ok(())
}

/// The default first-derivative step equals `cbrt(EPSILON)`.
#[test]
fn default_gradient_step_is_the_cube_root_of_machine_epsilon() {
    assert_eq!(DEFAULT_GRADIENT_STEP, f64::EPSILON.cbrt());
}
