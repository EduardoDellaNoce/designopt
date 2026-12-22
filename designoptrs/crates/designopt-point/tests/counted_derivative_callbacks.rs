//! Protect actual-scalar derivative callbacks and hard budgets, including swallowed probe errors.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::differentiation::CoordinateControl;
use designopt_point::differentiation::{ObjectiveHessian, finite_difference_gradient};
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, LocalOptions, ModifiedNewtonOptions,
    QuasiNewtonOptions, conjugate_gradient, modified_newton, quasi_newton, steepest_descent,
};
use designopt_point::trust_region::{TrustRegionOptions, trust_region};
use designopt_point::{
    LimitedMemoryBfgsOptions, Objective, ObjectiveGradient, OptimizationStatus, limited_memory_bfgs,
};
use ndarray::{ArrayView1, array};

/// All gradient methods can differentiate the actual scalar through a mutable counted callback.
#[test]
fn scalar_aware_derivative_callbacks_solve_with_exact_physical_objective_counts() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for method in ["lbfgs", "steepest", "conjugate", "quasi", "newton", "trust"] {
        let mut physical_calls = 0;
        let mut gradient_calls = 0;
        let mut hessian_calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            physical_calls += 1;
            Ok((x[0] - 0.2).powi(2) + 7.0)
        };
        let mut gradient =
            ObjectiveGradient::new(|scalar: &mut dyn Objective, point: ArrayView1<'_, f64>| {
                gradient_calls += 1;
                finite_difference_gradient(
                    scalar,
                    point,
                    Some(&bounds),
                    &CoordinateControl::Scalar(f64::EPSILON.sqrt()),
                    &CoordinateControl::Scalar(1.0),
                    None,
                )
            });
        let mut hessian =
            ObjectiveHessian::new(|scalar: &mut dyn Objective, point: ArrayView1<'_, f64>| {
                hessian_calls += 1;
                assert!(scalar.evaluate(point)? >= 7.0);
                Ok(array![[2.0]])
            });
        let local = LocalOptions {
            objective_tolerance: 0.0,
            gradient_tolerance: 1e-5,
            ..Default::default()
        };
        let callbacks = GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        };
        let (success, point, counts) = match method {
            "lbfgs" => {
                let r = limited_memory_bfgs(
                    &mut objective,
                    array![1.0].view(),
                    &bounds,
                    &LimitedMemoryBfgsOptions {
                        gradient_tolerance: 1e-5,
                        ..Default::default()
                    },
                    Some(&mut gradient),
                    None,
                )?;
                (r.success, r.point, r.counts)
            }
            "trust" => {
                let r = trust_region(
                    &mut objective,
                    array![1.0].view(),
                    &bounds,
                    &TrustRegionOptions {
                        gradient_tolerance: 1e-5,
                        ..Default::default()
                    },
                    Some(&mut gradient),
                    Some(&mut hessian),
                    None,
                    None,
                )?;
                (r.success, r.point, r.counts)
            }
            _ => {
                let r = match method {
                    "steepest" => steepest_descent(
                        &mut objective,
                        array![1.0].view(),
                        &bounds,
                        &local,
                        callbacks,
                    )?,
                    "conjugate" => conjugate_gradient(
                        &mut objective,
                        array![1.0].view(),
                        &bounds,
                        &ConjugateGradientOptions {
                            local,
                            ..Default::default()
                        },
                        callbacks,
                        None,
                    )?,
                    "quasi" => quasi_newton(
                        &mut objective,
                        array![1.0].view(),
                        &bounds,
                        &QuasiNewtonOptions {
                            local: local.clone(),
                            ..Default::default()
                        },
                        callbacks,
                    )?,
                    _ => modified_newton(
                        &mut objective,
                        array![1.0].view(),
                        &bounds,
                        &ModifiedNewtonOptions {
                            local: local.clone(),
                            ..Default::default()
                        },
                        callbacks,
                        Some(&mut hessian),
                    )?,
                };
                (r.success, r.point, r.counts)
            }
        };
        assert!(success, "{method}: {point:?}");
        assert!((point[0] - 0.2).abs() < 1e-5, "{method}");
        assert_eq!(counts.objective, physical_calls, "{method}");
        assert_eq!(counts.gradient, gradient_calls, "{method}");
        assert_eq!(counts.hessian, hessian_calls, "{method}");
        assert_eq!(counts.analytic_gradient, Some(gradient_calls), "{method}");
        assert_eq!(
            counts.analytic_hessian,
            if matches!(method, "newton" | "trust") {
                Some(hessian_calls)
            } else {
                None
            },
            "{method}"
        );
        assert!(gradient_calls > 0);
    }
    Ok(())
}

/// A callback that swallows objective exhaustion cannot fabricate stationarity with a zero gradient.
#[test]
fn swallowed_gradient_probe_budget_error_cannot_certify_convergence() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for method in ["lbfgs", "steepest", "trust"] {
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(x[0].powi(2))
        };
        let mut gradient =
            ObjectiveGradient::new(|scalar: &mut dyn Objective, point: ArrayView1<'_, f64>| {
                scalar.evaluate(point)?;
                assert!(scalar.evaluate(point).is_err());
                Ok(array![0.0])
            });
        let (status, success, point, counts, norm) = match method {
            "lbfgs" => {
                let r = limited_memory_bfgs(
                    &mut objective,
                    array![1.0].view(),
                    &bounds,
                    &LimitedMemoryBfgsOptions {
                        max_evaluations: Some(2),
                        ..Default::default()
                    },
                    Some(&mut gradient),
                    None,
                )?;
                (
                    r.status,
                    r.success,
                    r.point,
                    r.counts,
                    r.projected_gradient_norm,
                )
            }
            "trust" => {
                let r = trust_region(
                    &mut objective,
                    array![1.0].view(),
                    &bounds,
                    &TrustRegionOptions {
                        max_evaluations: Some(2),
                        ..Default::default()
                    },
                    Some(&mut gradient),
                    None,
                    None,
                    None,
                )?;
                (
                    r.status,
                    r.success,
                    r.point,
                    r.counts,
                    r.projected_gradient_norm,
                )
            }
            _ => {
                let r = steepest_descent(
                    &mut objective,
                    array![1.0].view(),
                    &bounds,
                    &LocalOptions {
                        max_evaluations: Some(2),
                        ..Default::default()
                    },
                    GradientCallbacks {
                        gradient: Some(&mut gradient),
                        ..Default::default()
                    },
                )?;
                (
                    r.status,
                    r.success,
                    r.point,
                    r.counts,
                    r.projected_gradient_norm,
                )
            }
        };
        assert_eq!(status, OptimizationStatus::MaxEvaluations, "{method}");
        assert!(!success);
        assert_eq!(point, array![1.0]);
        assert_eq!(counts.objective, 2);
        assert_eq!(calls, 2);
        assert_eq!(counts.gradient, 0);
        assert_eq!(counts.analytic_gradient, Some(1));
        assert_eq!(norm, None);
    }
    Ok(())
}

/// A Hessian callback cannot bypass the objective cap by swallowing its blocked scalar probe.
#[test]
fn swallowed_hessian_probe_budget_error_stops_without_an_unverified_step() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for trust in [false, true] {
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(x[0].powi(2))
        };
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
        let mut hessian =
            ObjectiveHessian::new(|scalar: &mut dyn Objective, point: ArrayView1<'_, f64>| {
                scalar.evaluate(point)?;
                assert!(scalar.evaluate(point).is_err());
                Ok(array![[2.0]])
            });
        let (status, success, point, counts) = if trust {
            let r = trust_region(
                &mut objective,
                array![1.0].view(),
                &bounds,
                &TrustRegionOptions {
                    max_evaluations: Some(2),
                    ..Default::default()
                },
                Some(&mut gradient),
                Some(&mut hessian),
                None,
                None,
            )?;
            (r.status, r.success, r.point, r.counts)
        } else {
            let r = modified_newton(
                &mut objective,
                array![1.0].view(),
                &bounds,
                &ModifiedNewtonOptions {
                    local: LocalOptions {
                        max_evaluations: Some(2),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                GradientCallbacks {
                    gradient: Some(&mut gradient),
                    ..Default::default()
                },
                Some(&mut hessian),
            )?;
            (r.status, r.success, r.point, r.counts)
        };
        assert_eq!(status, OptimizationStatus::MaxEvaluations);
        assert!(!success);
        assert_eq!(point, array![1.0]);
        assert_eq!(counts.objective, 2);
        assert_eq!(counts.hessian, 0);
        assert_eq!(counts.analytic_gradient, Some(1));
        assert_eq!(counts.analytic_hessian, Some(1));
        assert_eq!(calls, 2);
    }
    Ok(())
}
