//! Protect real constrained derivative contexts, policy extensions, and independent physical result signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedCallbacks, ConstrainedHessianModel,
    ConstrainedInnerResult, ConstrainedOptions, ConstraintJacobians, ConstraintResiduals,
    ConstraintTolerances, ContextConstraintJacobian, CustomInnerResult, FeasibleStartOptions,
    MmaSubproblem, MmaSubproblemContext, MmaSubproblemOptions, MmaSubproblemSelection,
    NonlinearConstraints, PenaltyOptions, RowBatchConstraints, SlpOptions, SqpHessian, SqpOptions,
    augmented_lagrangian_with_callbacks, feasible_start_with_callbacks, mma_subproblem,
    penalty_barrier_with_callbacks, sequential_linear_programming_with_callbacks,
    sequential_quadratic_programming_with_callbacks,
};
use designopt_point::differentiation::ObjectiveHessian;
use designopt_point::programming::{
    ActiveSetOptions, LinearProgram, QuadraticProgram, SimplexOptions, solve_linear_program,
    solve_quadratic_program,
};
use designopt_point::{Objective, ObjectiveGradient, OptimizationStatus, RowBatchObjective};
use ndarray::{Array1, Array2, ArrayView1, array};

/// Analytic providers receive the actual scalar and residual models during construction and endpoint verification.
#[test]
fn analytic_contexts_drive_sqp_and_augmented_lagrangian_to_a_physical_solution() -> Result<()> {
    for quadratic in [true, false] {
        let bounds = PointBounds::new(array![-2.0, -2.0], array![3.0, 3.0])?;
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2));
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![x[0] - 0.5], array![x[1] - 1.0])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
        let mut gradient_calls = 0;
        let mut gradient =
            ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
                gradient_calls += 1;
                let actual = scalar.evaluate(x)?;
                assert!((actual - ((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2))).abs() < 1e-12);
                Ok(array![2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)])
            });
        let mut jacobian_calls = 0;
        let mut jacobian = ContextConstraintJacobian::new(
            |model: &mut dyn designopt_point::constrained::ConstraintCallback,
             x: ArrayView1<'_, f64>| {
                jacobian_calls += 1;
                let actual = model.evaluate(x)?;
                assert_eq!(actual.inequality, array![x[0] - 0.5]);
                assert_eq!(actual.equality, array![x[1] - 1.0]);
                Ok(ConstraintJacobians {
                    inequality: array![[1.0, 0.0]],
                    equality: array![[0.0, 1.0]],
                })
            },
        );
        let mut hessian_calls = 0;
        let mut hessian =
            ObjectiveHessian::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
                hessian_calls += 1;
                assert!(
                    (scalar.evaluate(x)? - ((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2))).abs()
                        < 1e-12
                );
                Ok(Array2::eye(2) * 2.0)
            });
        let result = {
            let mut callbacks = ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                hessian: Some(&mut hessian),
                hessian_model: ConstrainedHessianModel::Objective,
                ..Default::default()
            };
            if quadratic {
                sequential_quadratic_programming_with_callbacks(
                    &mut objective,
                    array![0.0, 0.0].view(),
                    &bounds,
                    &mut constraints,
                    &SqpOptions::default(),
                    &mut callbacks,
                    None,
                )?
            } else {
                augmented_lagrangian_with_callbacks(
                    &mut objective,
                    array![0.0, 0.0].view(),
                    &bounds,
                    &mut constraints,
                    &AugmentedLagrangianOptions::default(),
                    &mut callbacks,
                    None,
                )?
            }
        };
        assert!(
            result.success,
            "quadratic={quadratic}: {:?}, {:?}, {:?}",
            result.status, result.point, result.stationarity
        );
        assert!((result.point[0] - 0.5).abs() < 2e-6 && (result.point[1] - 1.0).abs() < 2e-6);
        assert!(gradient_calls >= 2 && jacobian_calls >= 2);
        if quadratic {
            assert!(hessian_calls > 0);
            assert!(result.counts.hessian > 0);
        }
    }
    Ok(())
}

/// Objective-only derivative probes cannot invoke a configured analytic constraint Jacobian's physical callback.
#[test]
fn analytic_constraint_derivatives_leave_objective_probes_independent() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut jacobian = |_x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[1.0]],
            equality: Array2::zeros((0, 1)),
        })
    };
    let result = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &SqpOptions::default(),
        &mut ConstrainedCallbacks {
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success);
    assert!(result.counts.constraints < result.counts.objective);
    Ok(())
}

/// Move and solver hooks select a real local model; a convergence request cannot manufacture stationarity.
#[test]
fn custom_slp_policies_select_steps_without_bypassing_physical_verification() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        Ok(if x[0] > 0.7 {
            f64::INFINITY
        } else {
            (x[0] - 1.0).powi(2)
        })
    };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut moves = |_x: ArrayView1<'_, f64>, _allowance: f64, _bounds: &PointBounds| {
        DesignBox::new(array![0.25], array![0.30])
    };
    let mut solver_calls = 0;
    let mut solver = |program: &LinearProgram, options: &SimplexOptions| {
        solver_calls += 1;
        solve_linear_program(program, options)
    };
    let mut converge = |state: &designopt_point::ConvergenceState<'_>| {
        assert_eq!(state.tolerance, 0.123);
        true
    };
    let options = SlpOptions {
        common: ConstrainedOptions {
            max_iterations: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = sequential_linear_programming_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            linear_solver: Some(&mut solver),
            move_limits: Some(&mut moves),
            convergence: Some(&mut converge),
            convergence_tolerance: Some(0.123),
            ..Default::default()
        },
        None,
    )?;
    assert!((result.point[0] - 0.30).abs() < 1e-12);
    assert!(
        result.feasible == Some(true)
            && result.final_checked
            && !result.success
            && !result.converged
    );
    assert_eq!(result.status, OptimizationStatus::Stalled);
    assert_eq!(solver_calls, 1);

    Ok(())
}

/// Protected scalar and residual contexts remember work-limit errors even when a provider catches them.
#[test]
fn caught_derivative_budget_errors_cannot_report_convergence() -> Result<()> {
    for residual_budget in [false, true] {
        let bounds = PointBounds::new(array![-1.0], array![1.0])?;
        let mut objective = |_x: ArrayView1<'_, f64>| Ok(0.0);
        let mut residuals =
            |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut gradient =
            ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
                if !residual_budget {
                    for _ in 0..20 {
                        let _ = scalar.evaluate(x);
                    }
                }
                Ok(array![0.0])
            });
        let mut jacobian = ContextConstraintJacobian::new(
            |model: &mut dyn designopt_point::constrained::ConstraintCallback,
             x: ArrayView1<'_, f64>| {
                if residual_budget {
                    for _ in 0..20 {
                        let _ = model.evaluate(x);
                    }
                }
                Ok(ConstraintJacobians {
                    inequality: array![[0.0]],
                    equality: Array2::zeros((0, 1)),
                })
            },
        );
        let options = SqpOptions {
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
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success && !result.converged);
        assert!(result.counts.total() <= 3);
    }
    Ok(())
}

/// Analytic derivative hooks retain the method's ordinary raw-rejection contract.
#[test]
fn analytic_inner_derivatives_do_not_turn_positive_infinite_rejection_into_callback_failure()
-> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective = |_x: ArrayView1<'_, f64>| Ok(f64::INFINITY);
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
            .with_rejection();
    let mut gradient = |_x: ArrayView1<'_, f64>| Ok(array![0.0]);
    let result = augmented_lagrangian_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &AugmentedLagrangianOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    assert_eq!(result.objective_value, Some(f64::INFINITY));
    assert!(result.final_checked && !result.success && !result.converged);

    Ok(())
}

/// A reported program success cannot hide an infeasible affine step.
#[test]
fn custom_quadratic_success_requires_an_independently_feasible_model_step() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut solver =
        |program: &QuadraticProgram, start: ArrayView1<'_, f64>, options: &ActiveSetOptions| {
            let mut result = solve_quadratic_program(program, start, options)?;
            result.point[0] = 1.0;
            result.success = true;
            Ok(result)
        };
    let result = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &SqpOptions::default(),
        &mut ConstrainedCallbacks {
            quadratic_solver: Some(&mut solver),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    assert_eq!(result.point[0], 0.0);
    assert!(!result.success);
    Ok(())
}

/// Custom solver termination has its own meaning even when the provider sets an inconsistent success flag.
#[test]
fn custom_quadratic_success_does_not_override_work_limits_or_stops() -> Result<()> {
    for status in [
        OptimizationStatus::MaxEvaluations,
        OptimizationStatus::MaxIterations,
        OptimizationStatus::Stopped,
        OptimizationStatus::NumericalError,
    ] {
        let bounds = PointBounds::new(array![-2.0], array![2.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut solver =
            |program: &QuadraticProgram, start: ArrayView1<'_, f64>, options: &ActiveSetOptions| {
                let mut result = solve_quadratic_program(program, start, options)?;
                result.status = status;
                result.success = true;
                Ok(result)
            };
        let result = sequential_quadratic_programming_with_callbacks(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &SqpOptions::default(),
            &mut ConstrainedCallbacks {
                quadratic_solver: Some(&mut solver),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, status);
        assert!(!result.success && !result.converged);
        assert_eq!(result.point[0], 0.0);
    }
    Ok(())
}

/// An explicit negative-curvature Hessian still permits native bounded steps and physical first-order checks.
#[test]
fn explicit_indefinite_curvature_is_safeguarded_before_the_convex_subproblem() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0] * x[0]);
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![-2.0 * x[0]]);
    let mut hessian = |_x: ArrayView1<'_, f64>| Ok(array![[-2.0]]);
    let result = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &mut constraints,
        &SqpOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            hessian: Some(&mut hessian),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success && result.feasible == Some(true));
    assert_eq!(result.point[0], 2.0);
    assert_eq!(result.objective_value, Some(-4.0));
    assert!(result.counts.hessian > 0);
    Ok(())
}

/// A custom convergence policy can require continuation even at a physically stationary endpoint.
#[test]
fn false_convergence_policy_does_not_become_an_automatic_success() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut observed = 0;
    let mut convergence = |_state: &designopt_point::ConvergenceState<'_>| {
        observed += 1;
        false
    };
    let options = SqpOptions {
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
            convergence: Some(&mut convergence),
            ..Default::default()
        },
        None,
    )?;
    assert!(observed > 0);
    assert!(result.feasible == Some(true) && !result.success && !result.converged);
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    Ok(())
}

/// Custom inner solves retain their real stop reason and transformed scalar while physical checks remain independent.
#[test]
fn custom_inner_optimizer_stop_and_penalty_update_are_real_contracts() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] - 1.0]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(0, 1, 1e-6)?)?;
    let mut inner = |merit: &mut dyn Objective,
                     x: ArrayView1<'_, f64>,
                     _bounds: &PointBounds,
                     budget: Option<usize>| {
        assert!(budget.is_none());
        assert!((merit.evaluate(x)? - 9.0).abs() < 1e-12);
        Ok(CustomInnerResult {
            point: array![1.0],
            status: OptimizationStatus::Stopped,
            n_iterations: Some(1),
            message: "requested stop".into(),
        })
    };
    let result = augmented_lagrangian_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &AugmentedLagrangianOptions::default(),
        &mut ConstrainedCallbacks {
            inner_optimizer: Some(&mut inner),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.feasible == Some(true) && !result.success);
    assert!(matches!(
        result.history[0].inner_result,
        Some(ConstrainedInnerResult::Custom(_))
    ));

    let mut objective = |_x: ArrayView1<'_, f64>| Ok(0.0);
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut inner = |merit: &mut dyn Objective,
                     x: ArrayView1<'_, f64>,
                     _bounds: &PointBounds,
                     _budget: Option<usize>| {
        let _ = merit.evaluate(x)?;
        Ok(CustomInnerResult {
            point: x.to_owned(),
            status: OptimizationStatus::Converged,
            n_iterations: None,
            message: String::new(),
        })
    };
    let mut update = |initial: f64, current: f64, iteration: usize| {
        assert_eq!(initial, 1.0);
        assert_eq!(
            current,
            0.25_f64.powi(i32::try_from(iteration - 1).expect("small fixture iteration"))
        );
        Ok(current * 0.25)
    };
    let options = PenaltyOptions {
        common: ConstrainedOptions {
            max_iterations: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = penalty_barrier_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            inner_optimizer: Some(&mut inner),
            penalty_update: Some(&mut update),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.history[0].penalty_parameter, 1.0);
    assert_eq!(result.history[1].penalty_parameter, 0.25);
    assert!(result.feasible == Some(false) && !result.success);
    Ok(())
}

/// A custom feasibility optimizer cannot swallow its hard residual limit and return successful recovery.
#[test]
fn custom_recovery_keeps_swallowed_work_limits_separate_from_feasibility() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut inner = |scalar: &mut dyn Objective,
                     x: ArrayView1<'_, f64>,
                     _bounds: &PointBounds,
                     _cap: Option<usize>| {
        for _ in 0..10 {
            let _ = scalar.evaluate(x);
        }
        Ok(CustomInnerResult {
            point: x.to_owned(),
            status: OptimizationStatus::Converged,
            n_iterations: None,
            message: String::new(),
        })
    };
    let result = feasible_start_with_callbacks(
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &FeasibleStartOptions {
            max_evaluations: Some(3),
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            inner_optimizer: Some(&mut inner),
            ..Default::default()
        },
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(result.feasible == Some(true) && !result.success);
    assert_eq!(result.counts.constraints, 3);
    Ok(())
}

/// Standalone models retain analytic minima, artificial variables, and strict callback validation.
#[test]
fn standalone_reciprocal_models_reach_known_minima_and_reject_false_custom_success() -> Result<()> {
    let problem = MmaSubproblem {
        initial_point: array![0.9],
        positive_coefficients: array![[1.0], [0.0]],
        negative_coefficients: array![[1.0], [1.0]],
        constants: array![0.0, -0.4],
        lower_asymptote: array![-2.0],
        upper_asymptote: array![2.0],
        bounds: DesignBox::new(array![-1.0], array![1.0])?,
        equality_initial_values: Array1::zeros(0),
        equality_gradients: Array2::zeros((0, 1)),
    };
    let options = MmaSubproblemOptions {
        tolerance: 1e-12,
        ..Default::default()
    };
    let result = mma_subproblem(&problem, &options, None)?;
    assert_eq!(result.success, Some(true), "{}", result.message);
    assert!((result.point[0] - 0.5).abs() < 1e-9);
    assert!(result.artificial_variables[0].abs() < 1e-9);
    assert!((result.objective_value - 16.0 / 15.0).abs() < 1e-9);
    let mut dishonest = |_context: &MmaSubproblemContext| {
        Ok(MmaSubproblemSelection {
            variables: array![1.5, 0.0],
            success: Some(true),
        })
    };
    assert!(mma_subproblem(&problem, &options, Some(&mut dishonest)).is_err());
    let mut no_constraints = problem.clone();
    no_constraints.positive_coefficients = array![[1.0]];
    no_constraints.negative_coefficients = array![[1.0]];
    no_constraints.constants = array![0.0];
    let unconstrained = mma_subproblem(&no_constraints, &options, None)?;
    assert_eq!(unconstrained.success, Some(true));
    assert!(unconstrained.point[0].abs() < 1e-9);
    assert!(unconstrained.artificial_variables.is_empty());
    Ok(())
}

/// Row-batch objective and residual callbacks receive each SQP derivative stencil in one call per channel.
#[test]
fn row_batch_callbacks_receive_each_sqp_stencil_in_one_call_per_channel() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let goal = |x: ArrayView1<'_, f64>| (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2);
    let limit = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] + x[1] - 1.0], Array1::zeros(0))
    };
    let options = SqpOptions::default();
    let mut scalar = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(goal(x)) };
    let mut residual = |x: ArrayView1<'_, f64>| limit(x);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 1e-8)?)?;
    let expected = sequential_quadratic_programming_with_callbacks(
        &mut scalar,
        array![0.0, 0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks::default(),
        None,
    )?;
    let mut rows = RowBatchObjective::new(|points: ndarray::ArrayView2<'_, f64>| {
        Ok(points.rows().into_iter().map(goal).collect::<Array1<f64>>())
    });
    let mut residual_rows = RowBatchConstraints::new(|points: ndarray::ArrayView2<'_, f64>| {
        points
            .rows()
            .into_iter()
            .map(limit)
            .collect::<Result<Vec<_>>>()
    });
    let mut constraints = NonlinearConstraints::new(
        &mut residual_rows,
        ConstraintTolerances::uniform(1, 0, 1e-8)?,
    )?;
    let result = sequential_quadratic_programming_with_callbacks(
        &mut rows,
        array![0.0, 0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks::default(),
        None,
    )?;
    assert_eq!(result.point, expected.point);
    assert_eq!(result.status, expected.status);
    assert_eq!(result.counts.objective, expected.counts.objective);
    assert_eq!(result.counts.constraints, expected.counts.constraints);
    assert!(result.counts.objective_batches < expected.counts.objective_batches);
    assert!(result.counts.constraint_batches < expected.counts.constraint_batches);
    Ok(())
}

/// SQP rejects a Hessian callback with BFGS, which never calls it.
#[test]
fn sqp_rejects_a_hessian_callback_with_bfgs() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    for hessian_choice in [SqpHessian::DampedBfgs, SqpHessian::default()] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut hessian = |_x: ArrayView1<'_, f64>| Ok(array![[2.0]]);
        let options = SqpOptions {
            hessian: hessian_choice.clone(),
            ..Default::default()
        };
        let result = sequential_quadratic_programming_with_callbacks(
            &mut objective,
            array![0.5].view(),
            &bounds,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                hessian: Some(&mut hessian),
                ..Default::default()
            },
            None,
        );
        assert_eq!(result.is_ok(), hessian_choice != SqpHessian::DampedBfgs);
    }
    Ok(())
}

/// SQP rejects multiplier seeds with BFGS or with the objective Hessian, which never read them.
#[test]
fn sqp_rejects_multiplier_seeds_that_no_hessian_reads() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    for (hessian, hessian_model) in [
        (SqpHessian::DampedBfgs, ConstrainedHessianModel::Lagrangian),
        (SqpHessian::default(), ConstrainedHessianModel::Objective),
        (SqpHessian::default(), ConstrainedHessianModel::Lagrangian),
    ] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let options = SqpOptions {
            hessian: hessian.clone(),
            initial_inequality_multipliers: Some(array![1.0]),
            ..Default::default()
        };
        let mut callbacks = ConstrainedCallbacks {
            hessian_model,
            ..Default::default()
        };
        let result = sequential_quadratic_programming_with_callbacks(
            &mut objective,
            array![0.5].view(),
            &bounds,
            &mut constraints,
            &options,
            &mut callbacks,
            None,
        );
        let reads_seeds = hessian != SqpHessian::DampedBfgs
            && hessian_model == ConstrainedHessianModel::Lagrangian;
        assert_eq!(result.is_ok(), reads_seeds, "{hessian:?} {hessian_model:?}");
    }
    Ok(())
}
