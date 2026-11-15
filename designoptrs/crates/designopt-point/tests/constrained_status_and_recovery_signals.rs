//! Protect result signals, callback domains, and recovery limits of the constrained solvers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::*;
use designopt_point::line_search::{GoldenSectionOptions, LineSearchOptions};
use designopt_point::{OptimizationStatus, PatternSearchOptions, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};

/// MMA honors a true custom stop at the first completed, physically infeasible endpoint.
#[test]
fn mma_true_custom_stop_at_an_infeasible_design_ends_infeasible() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut always = |_: f64, _: f64, _: &ConstraintResiduals, _: usize, _: f64| true;
    let options = MovingAsymptotesOptions {
        common: ConstrainedOptions {
            max_iterations: 5,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = method_of_moving_asymptotes_with_callbacks(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            convergence: Some(&mut always),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert_eq!(result.solver_status, OptimizationStatus::Infeasible);
    assert_eq!(result.feasible, Some(false));
    assert!(!result.success);
    Ok(())
}

/// Custom MMA solvers may probe beyond the move box while remaining strictly between reciprocal poles.
#[test]
fn custom_mma_solver_may_probe_outside_move_bounds() -> Result<()> {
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
    let mut probing = |context: &MmaSubproblemContext| {
        let mut probe = context.initial_point.clone();
        probe[0] = context.bounds.upper[0] + 1e-4;
        assert!(context.objective(probe.view())?.is_finite());
        assert!(
            context
                .constraints(probe.view())?
                .iter()
                .all(|v| v.is_finite())
        );
        // Probes need not satisfy artificial-variable solution bounds either.
        probe[1] = -0.1;
        assert!(context.objective(probe.view())?.is_finite());
        assert!(
            context
                .constraints(probe.view())?
                .iter()
                .all(|v| v.is_finite())
        );
        Ok(MmaSubproblemSelection {
            variables: context.initial_point.clone(),
            success: None,
        })
    };
    let result = mma_subproblem(
        &problem,
        &MmaSubproblemOptions::default(),
        Some(&mut probing),
    )?;
    assert_eq!(result.success, None);
    let mut invalid_selection = |context: &MmaSubproblemContext| {
        let mut variables = context.initial_point.clone();
        variables[0] = context.bounds.upper[0] + 1e-4;
        Ok(MmaSubproblemSelection {
            variables,
            success: Some(true),
        })
    };
    assert!(
        mma_subproblem(
            &problem,
            &MmaSubproblemOptions::default(),
            Some(&mut invalid_selection)
        )
        .is_err()
    );
    Ok(())
}

/// A rounded move bound at a reciprocal pole produces a numerical result status, without a subproblem.
#[test]
fn rounding_scale_move_bounds_end_with_a_status() -> Result<()> {
    let bounds = PointBounds::new(array![1.0 - 2f64.powi(-46)], array![1.0 + 2f64.powi(-45)])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = MovingAsymptotesOptions {
        initial_asymptote_fraction: 0.01,
        common: ConstrainedOptions {
            max_iterations: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let outcome = method_of_moving_asymptotes(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    );
    assert!(
        outcome.is_ok(),
        "a representability limit must be a result status"
    );
    let result = outcome?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert_eq!(result.counts.subproblems, 0);
    assert_eq!(result.point, array![1.0]);
    assert!(!result.success);
    Ok(())
}

/// An inner merit-row limit permits later recovery starts while physical capacity remains available.
#[test]
fn recovery_inner_own_limit_does_not_end_restarts() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = FeasibleStartOptions {
        inner_solver: ConstrainedInnerSolver::PatternSearch(PatternSearchOptions {
            max_evaluations: Some(1),
            ..Default::default()
        }),
        random_restarts: 3,
        ..Default::default()
    };
    let result = feasible_start(array![0.0].view(), &bounds, &mut constraints, &options)?;
    assert_ne!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(result.counts.subproblems > 1);
    Ok(())
}

/// Rejected physical derivative probes produce an ordinary numerical stop for the enclosing penalty method.
#[test]
fn rejected_inner_derivative_probes_end_with_a_status() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(
            array![if x[0] == 0.5 { -1.0 } else { f64::INFINITY }],
            array![],
        )
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
            .with_rejection();
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let outcome = penalty_barrier_with_callbacks(
        &mut objective,
        array![0.5].view(),
        &bounds,
        &mut constraints,
        &PenaltyOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        None,
    );
    assert!(
        outcome.is_ok(),
        "unavailable physical derivatives must produce a solver status"
    );
    let result = outcome?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.point, array![0.5]);
    assert_eq!(result.feasible, Some(true));
    assert!(!result.success && !result.budget_exhausted);
    Ok(())
}

/// A fresh feasible residual verdict preserves convergence and the solver's accepted residual witness.
#[test]
fn unlimited_refresh_with_a_feasible_changed_residual_keeps_convergence() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2));
    let mut calls = 0usize;
    let mut residuals = |x: ArrayView1<'_, f64>| {
        calls += 1;
        ConstraintResiduals::new(array![x[0] - 0.9 - 1e-3 * (calls % 2) as f64], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut jacobian = |_x: ArrayView1<'_, f64>| {
        Ok(ConstraintJacobians {
            inequality: array![[1.0]],
            equality: Array2::zeros((0, 1)),
        })
    };
    let result = method_of_moving_asymptotes_with_callbacks(
        &mut objective,
        array![0.8].view(),
        &bounds,
        &mut constraints,
        &MovingAsymptotesOptions::default(),
        &mut ConstrainedCallbacks {
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!(result.success);
    assert_eq!(
        result.final_constraints.as_ref(),
        result.history.last().map(|r| &r.constraints)
    );
    Ok(())
}

/// Protects against a regression where a raw nonfinite value silently rejects a design by default.
/// A failed model evaluation stays visible, and only an explicit policy treats infinity as a signal.
#[test]
fn nonfinite_model_values_are_errors_unless_rejection_is_selected() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let options = SequentialOptions {
        common: ConstrainedOptions {
            max_iterations: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let cases = [
        (f64::INFINITY, -1.0),
        (0.0, f64::INFINITY),
        (0.0, f64::NEG_INFINITY),
    ];
    for (objective_value, residual_value) in cases {
        let mut objective = |_: ArrayView1<'_, f64>| Ok(objective_value);
        let mut residuals =
            |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![residual_value], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let denied = sequential_quadratic_programming(
            &mut objective,
            array![0.5].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        );
        assert!(denied.is_err());
        let mut constraints = constraints.with_rejection();
        sequential_quadratic_programming(
            &mut objective,
            array![0.5].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        )?;
    }
    Ok(())
}

/// Protects against a regression where a barrier start gate blocks a direct inner solver.
/// Differential evolution can reach the interior. A gradient inner solver still stops before a solve.
#[test]
fn barrier_start_gate_applies_only_to_a_gradient_inner_solver() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0 - x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut options = PenaltyOptions {
        mode: PenaltyMode::Barrier,
        ..Default::default()
    };
    options.common.max_iterations = 2;
    let direct = penalty_barrier(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(direct.feasible, Some(true));
    assert!(direct.counts.subproblems > 0);
    options.common.inner_solver = Some(ConstrainedInnerSolver::augmented_lagrangian_default());
    let gradient = penalty_barrier(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(gradient.status, OptimizationStatus::NoFeasibleStep);
    assert_eq!(gradient.counts.subproblems, 0);
    Ok(())
}

/// Protects against a regression where the absence of residual rows tightens the stationarity test by 1000.
#[test]
fn bound_only_stationarity_uses_the_default_constraint_tolerance() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut residuals);
    let result = sequential_quadratic_programming(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )?;
    assert!(result.success);
    assert!((result.stationarity_threshold.unwrap() - 1e-3).abs() < 1e-12);
    Ok(())
}

/// Protects against a regression where disabled line-search history changes the SQP stop status.
/// The merit rises in the search direction, so the search rejects its step at a last trial of zero.
#[test]
fn line_search_history_retention_does_not_change_the_sqp_status() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    for retain_history in [true, false] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0] + x[0].abs());
        let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
        let mut constraints = NonlinearConstraints::bound_only(&mut residuals);
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![1.0]);
        let mut options = SequentialOptions {
            use_bfgs: true,
            ..Default::default()
        };
        options.common.stationarity.verify = false;
        options.line_search_options = LineSearchOptions::GoldenSection(GoldenSectionOptions {
            retain_history,
            ..Default::default()
        });
        let result = sequential_quadratic_programming_with_callbacks(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::Converged);
    }
    Ok(())
}

/// Protects against a regression where one step controls the objective, Jacobian, and Hessian probes.
/// Each numerical derivative uses its own relative step.
#[test]
fn sqp_derivative_probes_use_separate_steps() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let objective_probes = std::cell::RefCell::new(Vec::new());
    let residual_probes = std::cell::RefCell::new(Vec::new());
    let mut objective = |x: ArrayView1<'_, f64>| {
        objective_probes.borrow_mut().push(x[0]);
        Ok(x[0] * x[0])
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        residual_probes.borrow_mut().push(x[0]);
        ConstraintResiduals::new(array![x[0] - 2.0], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut options = SequentialOptions {
        hessian_step: 0.1,
        ..Default::default()
    };
    options.common.max_iterations = 1;
    options.common.gradient_step = 1e-3;
    options.common.jacobian_step = 1e-2;
    sequential_quadratic_programming(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    let near = |values: &[f64], step: f64| values.iter().any(|x| (x.abs() - step).abs() < 1e-12);
    let objective_probes = objective_probes.into_inner();
    let residual_probes = residual_probes.into_inner();
    assert!(near(&objective_probes, 1e-3) && near(&objective_probes, 0.1));
    assert!(!near(&objective_probes, 1e-2));
    assert!(near(&residual_probes, 1e-2) && !near(&residual_probes, 1e-3));
    Ok(())
}
