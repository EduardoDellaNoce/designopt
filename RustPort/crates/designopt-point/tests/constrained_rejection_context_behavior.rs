//! Protect constrained scalar domains, counted derivative contexts, and independent physical evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedHessianModel, ConstrainedOptions, ConstraintCallback,
    ConstraintJacobians, ConstraintResiduals, ConstraintTolerances, ContextConstraintJacobian,
    NonlinearConstraints, SequentialOptions, sequential_quadratic_programming_with_callbacks,
};
use designopt_point::differentiation::ObjectiveHessian;
use designopt_point::{Objective, ObjectiveGradient, OptimizationStatus};
use ndarray::{Array2, ArrayView1, array};

/// A valid rejection probe must expose positive infinity through the original scalar context.
#[test]
fn original_gradient_context_preserves_positive_infinite_rejection() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut physical_calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        physical_calls += 1;
        Ok(if x[0] > 0.75 {
            f64::INFINITY
        } else {
            x[0] * x[0]
        })
    };
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
            .with_rejection();
    let mut rejected_probes = 0;
    let mut gradient =
        ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            let rejected = scalar.evaluate(array![1.0].view())?;
            assert_eq!(rejected, f64::INFINITY);
            rejected_probes += 1;
            Ok(array![2.0 * x[0]])
        });
    let outcome = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        None,
    );
    assert!(
        outcome.is_ok(),
        "an ordinary raw rejection became a callback error"
    );
    let result = outcome?;
    assert!(result.success && result.final_checked && result.converged);
    // Numerical Hessians and the selected search need not produce an exactly representable zero.
    assert!(result.point[0].abs() <= 1e-12);
    assert!(
        result
            .objective_value
            .is_some_and(|value| (0.0..=1e-24).contains(&value))
    );
    assert_eq!(result.counts.objective, physical_calls);
    assert_eq!(result.rejected_evaluations, rejected_probes);
    assert!(rejected_probes > 0);
    assert_eq!(result.finite_view_clips, 0);
    Ok(())
}

/// Hessian probes have a hard objective cap, even when the provider catches the blocked-probe error.
#[test]
fn hessian_context_preserves_caught_objective_budget_failures() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective_calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        objective_calls += 1;
        Ok((x[0] - 1.0).powi(2))
    };
    let mut constraint_calls = 0;
    let mut residuals = |_x: ArrayView1<'_, f64>| {
        constraint_calls += 1;
        ConstraintResiduals::new(array![-1.0], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 1.0)]);
    let mut jacobian = |_x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[0.0]],
            equality: Array2::zeros((0, 1)),
        })
    };
    let mut denied_probes = 0;
    let mut hessian =
        ObjectiveHessian::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            for _ in 0..20 {
                if scalar.evaluate(x).is_err() {
                    denied_probes += 1;
                }
            }
            Ok(array![[2.0]])
        });
    let options = SequentialOptions {
        common: ConstrainedOptions {
            max_evaluations: Some(3),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            hessian: Some(&mut hessian),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    // The total cap admits the initial objective/residual and one objective-only Hessian probe.
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.counts.constraints, 1);
    assert_eq!(result.counts.total(), 3);
    assert_eq!(result.counts.objective, objective_calls);
    assert_eq!(result.counts.constraints, constraint_calls);
    assert!(denied_probes > 0 && result.budget_exhausted);
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.objective_value, Some(1.0));
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.n_iterations, 0);
    assert!(!result.success && result.final_checked);
    Ok(())
}

/// Lagrangian Hessian contexts include nonzero physical multipliers after an accepted constrained step.
#[test]
fn hessian_context_uses_updated_nonzero_physical_multipliers() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        Ok(if x[0] > 1.5 {
            f64::INFINITY
        } else {
            (x[0] - 1.0).powi(2)
        })
    };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
            .with_rejection();
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 1.0)]);
    let mut jacobian = ContextConstraintJacobian::new(
        |model: &mut dyn ConstraintCallback, x: ArrayView1<'_, f64>| {
            assert_eq!(model.evaluate(x)?.inequality, array![x[0] - 0.5]);
            Ok(ConstraintJacobians {
                inequality: array![[1.0]],
                equality: Array2::zeros((0, 1)),
            })
        },
    );
    let mut hessian_calls = 0;
    let mut second_context = None;
    let mut hessian =
        ObjectiveHessian::new(|scalar: &mut dyn Objective, _x: ArrayView1<'_, f64>| {
            hessian_calls += 1;
            assert_eq!(scalar.evaluate(array![2.0].view())?, f64::INFINITY);
            let probe = scalar.evaluate(array![0.0].view())?;
            if hessian_calls == 1 {
                assert_eq!(probe, 1.0);
            }
            if hessian_calls == 2 {
                second_context = Some(probe);
            }
            Ok(array![[2.0]])
        });
    let mut keep_going = |_old: f64, _new: f64, _r: &ConstraintResiduals, _i: usize, _t: f64| false;
    let options = SequentialOptions {
        common: ConstrainedOptions {
            max_iterations: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            hessian: Some(&mut hessian),
            hessian_model: ConstrainedHessianModel::Lagrangian,
            convergence: Some(&mut keep_going),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(second_context, Some(0.5));
    assert_eq!(result.rejected_evaluations, hessian_calls);
    assert_eq!(result.finite_view_clips, 0);
    assert!(!result.success);
    Ok(())
}

/// Original-objective Hessian contexts retain the same raw rejection domain as gradient contexts.
#[test]
fn original_hessian_context_preserves_positive_infinite_rejection() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut physical_calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        physical_calls += 1;
        Ok(if x[0] > 0.75 {
            f64::INFINITY
        } else {
            x[0] * x[0]
        })
    };
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
            .with_rejection();
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let mut rejected_probes = 0;
    let mut hessian =
        ObjectiveHessian::new(|scalar: &mut dyn Objective, _x: ArrayView1<'_, f64>| {
            assert_eq!(scalar.evaluate(array![1.0].view())?, f64::INFINITY);
            rejected_probes += 1;
            Ok(array![[2.0]])
        });
    let outcome = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            hessian: Some(&mut hessian),
            hessian_model: ConstrainedHessianModel::Objective,
            ..Default::default()
        },
        None,
    );
    assert!(
        outcome.is_ok(),
        "an ordinary raw rejection became a Hessian callback error"
    );
    let result = outcome?;
    assert!(result.success && result.final_checked && result.converged);
    assert_eq!(result.objective_value, Some(0.0));
    assert_eq!(result.counts.objective, physical_calls);
    assert_eq!(result.rejected_evaluations, rejected_probes);
    assert!(rejected_probes > 0);
    assert_eq!(result.finite_view_clips, 0);
    Ok(())
}

/// Final rejection invalidates first-order evidence while the solver's accepted residual witness stays intact.
#[test]
fn final_qualification_preserves_objective_witness_and_checks_unlimited_residuals() -> Result<()> {
    for reject_objective in [false, true] {
        let bounds = PointBounds::new(array![0.0], array![0.0])?;
        let mut objective_calls = 0;
        let mut objective = |_x: ArrayView1<'_, f64>| {
            objective_calls += 1;
            Ok(if reject_objective && objective_calls == 2 {
                f64::INFINITY
            } else {
                0.0
            })
        };
        let mut constraint_calls = 0;
        let mut residuals = |_x: ArrayView1<'_, f64>| {
            constraint_calls += 1;
            ConstraintResiduals::new(
                array![if !reject_objective && constraint_calls == 2 {
                    f64::INFINITY
                } else {
                    -1.0
                }],
                array![],
            )
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
                .with_rejection();
        let mut gradient = |_x: ArrayView1<'_, f64>| Ok(array![0.0]);
        let mut jacobian = |_x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[0.0]],
                equality: Array2::zeros((0, 1)),
            })
        };
        let result = sequential_quadratic_programming_with_callbacks(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &SequentialOptions::default(),
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                ..Default::default()
            },
            None,
        )?;
        assert!(result.final_checked);
        assert_eq!(constraint_calls, 2);
        if reject_objective {
            // Final qualification reuses the selected objective instead of making a new observation.
            assert_eq!(objective_calls, 1);
            assert_eq!(result.objective_value, Some(0.0));
            assert!(result.success && result.converged);
        } else {
            assert!(!result.success && !result.converged);
            assert_eq!(result.status, OptimizationStatus::Infeasible);
            assert_eq!(result.solver_status, OptimizationStatus::Infeasible);
            assert_eq!(result.stationarity, None);
            assert_eq!(result.feasible, Some(false));
            assert_eq!(result.final_constraints.unwrap().inequality[0], -1.0);
        }
    }
    Ok(())
}

/// Raw derivative contexts reject NaN and negative infinity instead of treating them as valid rejections.
#[test]
fn original_derivative_contexts_reject_invalid_raw_scalar_values() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    for invalid in [f64::NAN, f64::NEG_INFINITY] {
        for probe_hessian in [false, true] {
            let mut objective =
                |x: ArrayView1<'_, f64>| Ok(if x[0] > 0.75 { invalid } else { x[0] * x[0] });
            let mut residuals =
                |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
            let mut constraints = NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(1, 0, 1e-6)?,
            )?;
            let mut gradient =
                ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
                    if !probe_hessian {
                        scalar.evaluate(array![1.0].view())?;
                    }
                    Ok(array![2.0 * x[0]])
                });
            let mut hessian =
                ObjectiveHessian::new(|scalar: &mut dyn Objective, _x: ArrayView1<'_, f64>| {
                    scalar.evaluate(array![1.0].view())?;
                    Ok(array![[2.0]])
                });
            let outcome = sequential_quadratic_programming_with_callbacks(
                &mut objective,
                array![0.5].view(),
                &bounds,
                &mut constraints,
                &SequentialOptions::default(),
                &mut ConstrainedCallbacks {
                    gradient: Some(&mut gradient),
                    hessian: Some(&mut hessian),
                    hessian_model: ConstrainedHessianModel::Objective,
                    ..Default::default()
                },
                None,
            );
            assert!(matches!(outcome, Err(DesignOptError::Evaluation(_))));
        }
    }
    Ok(())
}
