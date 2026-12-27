//! Protect analytic callback availability independently of objective admission and completed derivatives.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::differentiation::Hessian;
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, LocalOptions, ModifiedNewtonOptions,
    QuasiNewtonOptions, conjugate_gradient, modified_newton, quasi_newton, steepest_descent,
};
use designopt_point::trust_region::{TrustRegionOptions, trust_region};
use designopt_point::{Gradient, LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs};
use ndarray::{Array1, Array2, ArrayView1, array};
use std::cell::Cell;

/// Supplied derivatives remain available when the initial objective is denied or the iteration limit prevents their invocation.
#[test]
fn supplied_analytic_callbacks_report_zero_attempts_before_the_first_derivative() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for deny_initial in [true, false] {
        for method in ["lbfgs", "steepest", "conjugate", "quasi", "newton", "trust"] {
            let objective_calls = Cell::new(0);
            let mut objective = |x: ArrayView1<'_, f64>| {
                objective_calls.set(objective_calls.get() + 1);
                Ok(x[0].powi(2))
            };
            let mut gradient = |_x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
                panic!("the fixture must not invoke an analytic gradient")
            };
            let mut hessian = |_x: ArrayView1<'_, f64>| -> Result<Array2<f64>> {
                panic!("the fixture must not invoke an analytic Hessian")
            };
            let cap = deny_initial.then_some(0);
            let iterations = usize::from(deny_initial);
            let counts = match method {
                "lbfgs" => {
                    limited_memory_bfgs(
                        &mut objective,
                        array![1.0].view(),
                        &bounds,
                        &LimitedMemoryBfgsOptions {
                            max_evaluations: cap,
                            max_iterations: iterations,
                            ..Default::default()
                        },
                        Some(&mut gradient as &mut dyn Gradient),
                        None,
                    )?
                    .counts
                }
                "trust" => {
                    trust_region(
                        &mut objective,
                        array![1.0].view(),
                        &bounds,
                        &TrustRegionOptions {
                            max_evaluations: cap,
                            max_iterations: iterations,
                            ..Default::default()
                        },
                        Some(&mut gradient as &mut dyn Gradient),
                        Some(&mut hessian as &mut dyn Hessian),
                        None,
                        None,
                    )?
                    .counts
                }
                _ => {
                    let options = LocalOptions {
                        max_evaluations: cap,
                        max_iterations: iterations,
                        ..Default::default()
                    };
                    let callbacks = GradientCallbacks {
                        gradient: Some(&mut gradient),
                        ..Default::default()
                    };
                    match method {
                        "steepest" => {
                            steepest_descent(
                                &mut objective,
                                array![1.0].view(),
                                &bounds,
                                &options,
                                callbacks,
                            )?
                            .counts
                        }
                        "conjugate" => {
                            conjugate_gradient(
                                &mut objective,
                                array![1.0].view(),
                                &bounds,
                                &ConjugateGradientOptions {
                                    local: options,
                                    ..Default::default()
                                },
                                callbacks,
                                None,
                            )?
                            .counts
                        }
                        "quasi" => {
                            quasi_newton(
                                &mut objective,
                                array![1.0].view(),
                                &bounds,
                                &QuasiNewtonOptions {
                                    local: options,
                                    ..Default::default()
                                },
                                callbacks,
                            )?
                            .counts
                        }
                        _ => {
                            modified_newton(
                                &mut objective,
                                array![1.0].view(),
                                &bounds,
                                &ModifiedNewtonOptions {
                                    local: options,
                                    ..Default::default()
                                },
                                callbacks,
                                Some(&mut hessian),
                            )?
                            .counts
                        }
                    }
                }
            };
            assert_eq!(
                counts.analytic_gradient,
                Some(0),
                "{method}, denied={deny_initial}"
            );
            assert_eq!(
                counts.analytic_hessian,
                if matches!(method, "newton" | "trust") {
                    Some(0)
                } else {
                    None
                },
                "{method}, denied={deny_initial}"
            );
            assert_eq!(counts.analytic_constraint_jacobian, None);
            assert_eq!(counts.gradient, 0);
            assert_eq!(counts.hessian, 0);
            assert_eq!(counts.objective, usize::from(!deny_initial));
            assert_eq!(counts.objective_batches, objective_calls.get());
            assert_eq!(counts.objective, objective_calls.get());
        }
    }
    Ok(())
}
