//! Protect physical feasibility, original scalar values, and truthful constrained termination.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::OptimizationStatus;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedInnerSolver, ConstrainedOptions, ConstraintResiduals,
    ConstraintTolerances, FeasibleStartOptions, InnerDifferentialEvolution,
    MovingAsymptotesOptions, NonlinearConstraints, PenaltyFunction, PenaltyMode, PenaltyOptions,
    SequentialOptions, augmented_lagrangian, feasible_start, method_of_moving_asymptotes,
    penalty_barrier, sequential_linear_programming, sequential_quadratic_programming,
};
use designopt_point::gradient_methods::LocalOptions;
use ndarray::{ArrayView1, array};

/// Enforce an equality and active inequality while retaining the original objective scalar.
#[test]
fn augmented_lagrangian_reaches_a_known_mixed_constraint_solution() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![x[1] - 1.0]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
    let result = augmented_lagrangian(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        &mut constraints,
        &AugmentedLagrangianOptions::default(),
        None,
    )?;
    assert!(
        result.success,
        "{}: {:?}, stationarity {:?}, complementarity {:?}, point {:?}",
        result.message, result.status, result.stationarity, result.complementarity, result.point
    );
    assert!(result.final_checked && result.feasible == Some(true) && result.converged);
    assert!((result.point[0] - 0.5).abs() < 2e-6);
    assert!((result.point[1] - 1.0).abs() < 2e-6);
    assert!((result.objective_value.unwrap() - 3.25).abs() < 1e-5);
    assert!((result.inequality_multipliers[0] - 3.0).abs() < 2e-4);
    assert!((result.equality_multipliers[0] - 2.0).abs() < 2e-4);
    Ok(())
}

/// Exterior penalties and strict barriers use different defining terms but the same physical optimum.
#[test]
fn penalty_and_barrier_keep_physical_objectives_and_first_order_evidence() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for mode in [PenaltyMode::Exterior, PenaltyMode::Barrier] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let options = PenaltyOptions {
            mode,
            ..Default::default()
        };
        let result = penalty_barrier(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        )?;
        assert!(
            result.success,
            "mode {:?}, status {:?}, point {:?}, stationarity {:?}",
            mode, result.status, result.point, result.stationarity
        );
        assert!((result.point[0] - 0.5).abs() < 3e-6);
        assert!((result.objective_value.unwrap() - 0.25).abs() < 3e-6);
        assert!(result.final_constraints.unwrap().inequality[0] <= 1e-6);
    }
    Ok(())
}

/// Hock-Schittkowski 71 reaches its known minimum 17.014 from its standard start.
/// Protects against a rounding-level outward step component at an active bound limiting the merit
/// search to step zero, which stopped at an infeasible design.
#[test]
fn sqp_step_at_an_active_bound_reaches_the_known_minimum() -> Result<()> {
    let bounds = PointBounds::new(array![1.0, 1.0, 1.0, 1.0], array![5.0, 5.0, 5.0, 5.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(
            array![25.0 - x[0] * x[1] * x[2] * x[3]],
            array![x.iter().map(|v| v * v).sum::<f64>() - 40.0],
        )
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
    let result = sequential_quadratic_programming(
        &mut objective,
        array![1.0, 5.0, 5.0, 1.0].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )?;
    assert!(result.success, "{:?}", result.status);
    assert!((result.objective_value.unwrap() - 17.014).abs() < 1e-2);
    Ok(())
}

/// A rejected Hessian difference probe keeps the last curvature, so explicit rejection does not end SQP.
/// Protects against the exact-Hessian route raising an error where every other route returns a status.
#[test]
fn sqp_keeps_its_curvature_when_a_hessian_probe_is_rejected() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0], array![3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        Ok(if x[0] > 1.5 {
            f64::INFINITY
        } else {
            (x[0] - 1.0).powi(2)
        })
    };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 3.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
            .with_rejection();
    let result = sequential_quadratic_programming(
        &mut objective,
        array![1.5 - 1e-6].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        None,
    )?;
    assert!(result.success, "{:?}, {:?}", result.status, result.point);
    assert!((result.point[0] - 1.0).abs() < 1e-5);
    Ok(())
}

/// Raw rejection must remain visible, and neither callback may cross its hard cap.
#[test]
fn rejected_models_and_budget_exhaustion_cannot_report_convergence() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective_calls = 0;
    let mut residual_calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| {
        objective_calls += 1;
        Ok(f64::INFINITY)
    };
    let mut residuals = |_x: ArrayView1<'_, f64>| {
        residual_calls += 1;
        ConstraintResiduals::new(array![f64::INFINITY], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?
            .with_rejection();
    let options = AugmentedLagrangianOptions {
        common: ConstrainedOptions {
            max_evaluations: Some(8),

            ..Default::default()
        },
        ..Default::default()
    };
    let result = augmented_lagrangian(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert!(!result.success && result.feasible == Some(false) && !result.converged);
    assert_eq!(result.objective_value, Some(f64::INFINITY));
    assert_eq!(
        result.final_constraints.unwrap().inequality[0],
        f64::INFINITY
    );
    assert!(result.finite_view_clips > 0 && result.rejected_evaluations > 0);
    assert_eq!(result.counts.objective, objective_calls);
    assert_eq!(result.counts.constraints, residual_calls);
    assert!(objective_calls + residual_calls <= 8);
    Ok(())
}

/// A zero budget cannot silently run either model, including final verification.
#[test]
fn zero_budget_returns_no_constraint_evidence() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective =
        |_x: ArrayView1<'_, f64>| -> Result<f64> { panic!("zero objective budget") };
    let mut residuals = |_x: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
        panic!("zero constraint budget")
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = PenaltyOptions {
        common: ConstrainedOptions {
            max_evaluations: Some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = penalty_barrier(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.final_checked && !result.success && result.feasible.is_none());
    assert!(result.objective_value.is_none() && result.final_constraints.is_none());
    let recovery = feasible_start(
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &FeasibleStartOptions {
            max_evaluations: Some(0),
            ..Default::default()
        },
    )?;
    assert_eq!(recovery.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(recovery.solver_status, OptimizationStatus::MaxEvaluations);
    assert!(recovery.feasible.is_none() && recovery.constraints.is_none());
    assert!(!recovery.success && !recovery.final_checked);
    Ok(())
}

/// Recovery finds strict inequality interiors while respecting equality tolerances and fixed coordinates.
#[test]
fn feasible_start_recovers_an_interior_without_an_objective() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, 3.0], array![2.0, 3.0])?;
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![x[1] - 3.0]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
    let options = FeasibleStartOptions {
        strict_margin: 0.1,
        random_restarts: 0,
        max_evaluations: Some(200),
        ..Default::default()
    };
    let result = feasible_start(array![1.5, 3.0].view(), &bounds, &mut constraints, &options)?;
    assert!(result.success && result.feasible == Some(true) && result.final_checked);
    assert!(result.point[0] <= 0.4);
    assert_eq!(result.point[1], 3.0);
    assert_eq!(result.counts.objective, 0);
    assert!(result.counts.constraints <= 200);
    Ok(())
}

/// A changed final physical callback invalidates cached first-order evidence.
///
/// The model changes between calls, so the test turns observation reuse off: every observation
/// is then fresh, and the final independent check sees the changed residual.
#[test]
fn final_independent_residual_check_rejects_changed_physical_models() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![0.0])?;
    let mut calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| Ok(0.0);
    let mut residuals = |_x: ArrayView1<'_, f64>| {
        calls += 1;
        ConstraintResiduals::new(array![if calls >= 4 { 1.0 } else { -1.0 }], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = augmented_lagrangian(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &AugmentedLagrangianOptions {
            reuse_observations: false,
            ..Default::default()
        },
        None,
    )?;
    assert!(result.final_checked);
    assert!(!result.success && result.feasible == Some(false) && !result.converged);
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    Ok(())
}

/// Native affine and quadratic subproblems both reach an analytic constrained optimum.
#[test]
fn sequential_models_reach_a_known_mixed_constraint_solution() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?;
    for quadratic in [false, true] {
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2) + (x[1] - 2.0).powi(2));
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![x[0] - 0.5, f64::NEG_INFINITY], array![x[1] - 1.0])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(2, 1, 1e-6)?)?
                .with_rejection();
        let options = SequentialOptions::default();
        let result = if quadratic {
            sequential_quadratic_programming(
                &mut objective,
                array![0.0, 0.0].view(),
                &bounds,
                &mut constraints,
                &options,
                None,
            )?
        } else {
            sequential_linear_programming(
                &mut objective,
                array![0.0, 0.0].view(),
                &bounds,
                &mut constraints,
                &options,
                None,
            )?
        };
        assert!(
            result.success,
            "quadratic {quadratic}: {:?}, {:?}, {:?}",
            result.status, result.point, result.stationarity
        );
        assert!((result.point[0] - 0.5).abs() < 2e-6 && (result.point[1] - 1.0).abs() < 2e-6);
        assert!((result.objective_value.unwrap() - 3.25).abs() < 1e-5);
        assert_eq!(result.inequality_multipliers[1], 0.0);
        assert!(result.counts.subproblems > 0);
        assert!(
            result
                .history
                .iter()
                .any(|record| record.program_result.is_some())
        );
    }
    Ok(())
}

/// A tiny squared residual can underflow, but physical feasibility still uses the original residual.
#[test]
fn recovery_does_not_confuse_squared_underflow_with_feasibility() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![0.0])?;
    let mut residuals =
        |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1e-200], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let result = feasible_start(
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &FeasibleStartOptions {
            random_restarts: 0,
            ..Default::default()
        },
    )?;
    assert!(!result.success && result.feasible == Some(false));
    assert_eq!(result.constraints.unwrap().inequality[0], 1e-200);
    Ok(())
}

/// Reciprocal models handle an active inequality, a moving equality coordinate, and a fixed coordinate.
#[test]
fn moving_asymptotes_reaches_a_known_inequality_solution() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, -2.0, 3.0], array![2.0, 3.0, 3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![x[1] - 1.0]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
    let result = method_of_moving_asymptotes(
        &mut objective,
        array![0.0, 0.0, 3.0].view(),
        &bounds,
        &mut constraints,
        &MovingAsymptotesOptions::default(),
        None,
    )?;
    assert!(
        result.success,
        "{:?}: {:?}, stationarity {:?}, comp {:?}",
        result.status, result.point, result.stationarity, result.complementarity
    );
    assert!((result.point[0] - 0.5).abs() < 2e-6);
    assert!((result.point[1] - 1.0).abs() < 2e-6);
    assert_eq!(result.point[2], 3.0);
    assert!((result.objective_value.unwrap() - 1.25).abs() < 5e-6);
    assert!(
        result
            .history
            .iter()
            .any(|record| record.approximation_result.is_some())
    );
    Ok(())
}

/// An unused fixed coordinate cannot change optimization of a separate free coordinate.
#[test]
fn moving_asymptotes_preserves_free_optimization_with_large_fixed_coordinates() -> Result<()> {
    let mut reference_point: Option<f64> = None;
    for fixed in [3.0, 1e20] {
        let bounds = PointBounds::new(array![-2.0, fixed], array![2.0, fixed])?;
        let mut objective = |x: ArrayView1<'_, f64>| {
            assert_eq!(x[1], fixed);
            Ok((x[0] - 1.0).powi(2))
        };
        let mut residuals = |x: ArrayView1<'_, f64>| {
            assert_eq!(x[1], fixed);
            ConstraintResiduals::new(array![x[0] - 0.5], array![])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let result = method_of_moving_asymptotes(
            &mut objective,
            array![0.0, fixed].view(),
            &bounds,
            &mut constraints,
            &MovingAsymptotesOptions::default(),
            None,
        )?;
        assert!(
            result.success && result.feasible == Some(true) && result.converged,
            "fixed={fixed}: {:?}, {:?}",
            result.status,
            result.point
        );
        assert_eq!(result.point[1], fixed);
        assert!((result.point[0] - 0.5).abs() < 2e-6);
        assert!((result.objective_value.unwrap() - 0.25).abs() < 2e-6);
        if let Some(reference) = reference_point {
            assert!((result.point[0] - reference).abs() < 1e-10);
        } else {
            reference_point = Some(result.point[0]);
        }
    }
    Ok(())
}

/// Protect the reference defaults: penalty subproblems use differential evolution, which needs
/// finite bounds, and augmented Lagrangian subproblems use quasi-Newton, which accepts them.
/// A seeded rerun must repeat exactly.
#[test]
fn default_inner_solvers_follow_the_reference_methods() -> Result<()> {
    let run_penalty = |lower: f64, seed: u64| {
        let bounds = PointBounds::new(array![lower], array![2.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let options = PenaltyOptions {
            common: ConstrainedOptions {
                inner_solver: Some(ConstrainedInnerSolver::DifferentialEvolution(
                    InnerDifferentialEvolution {
                        seed,
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
            ..Default::default()
        };
        penalty_barrier(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        )
    };
    assert!(run_penalty(f64::NEG_INFINITY, 1).is_err());
    let first = run_penalty(-2.0, 1)?;
    let second = run_penalty(-2.0, 1)?;
    assert_eq!(first.point, second.point);
    assert!(first.success && (first.point[0] - 0.5).abs() < 3e-6);

    let bounds = PointBounds::new(array![f64::NEG_INFINITY], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = augmented_lagrangian(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &AugmentedLagrangianOptions::default(),
        None,
    )?;
    assert!(result.success && (result.point[0] - 0.5).abs() < 2e-6);
    Ok(())
}

/// Protect against an uncounted row probe: an omitted tolerance gets its rows from the first counted
/// residual call, so the callback count equals the reported count, and a zero budget makes no call.
/// A multiplier seed still needs the matching row count, and it is checked once that count is known.
#[test]
fn omitted_tolerance_counts_every_residual_call() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for budget in [Some(0), Some(1), Some(40)] {
        for method in ["augmented-lagrangian", "sqp"] {
            let calls = std::cell::Cell::new(0);
            let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
            let mut residuals = |x: ArrayView1<'_, f64>| {
                calls.set(calls.get() + 1);
                ConstraintResiduals::new(array![x[0] - 0.5], array![])
            };
            let mut constraints =
                NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
            let common = ConstrainedOptions {
                max_evaluations: budget,
                ..Default::default()
            };
            let result = if method == "sqp" {
                let options = SequentialOptions {
                    common,
                    ..Default::default()
                };
                sequential_quadratic_programming(
                    &mut objective,
                    array![0.0].view(),
                    &bounds,
                    &mut constraints,
                    &options,
                    None,
                )?
            } else {
                let options = AugmentedLagrangianOptions {
                    common,
                    ..Default::default()
                };
                augmented_lagrangian(
                    &mut objective,
                    array![0.0].view(),
                    &bounds,
                    &mut constraints,
                    &options,
                    None,
                )?
            };
            let rows_known = constraints.rows_known();
            drop(constraints);
            assert_eq!(
                calls.get(),
                result.counts.constraints,
                "{method} {budget:?}"
            );
            assert_eq!(rows_known, calls.get() > 0, "{method} {budget:?}");
            if budget.is_some_and(|limit| limit < 2) {
                assert_eq!(calls.get(), 0, "{method} {budget:?}");
                assert!(result.inequality_multipliers.is_empty());
            }
        }
    }
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let options = SequentialOptions {
        initial_inequality_multipliers: Some(array![1.0, 1.0]),
        ..Default::default()
    };
    let error = sequential_quadratic_programming(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    );
    assert!(error.is_err());
    Ok(())
}

/// A custom equality penalty replaces `h^2` in the subproblem and in its recorded multiplier.
///
/// Fixture: minimize `(x - 2)^2` subject to `h(x) = x - 1 = 0` on `[-5, 5]` from `x = 0`, factor `0.5`,
/// one outer iteration, and the quasi-Newton inner solver. With `P_e(h) = h^4` the subproblem
/// `(x - 2)^2 + 2 (x - 1)^4` has its minimum at `x = 1.5`, and the multiplier is
/// `P_e'(0.5) / 0.5 = 4 * 0.5^3 / 0.5 = 1`. The default `h^2` gives `x = 4/3` and `2 * (1/3) / 0.5 = 4/3`.
/// Both modes build the same subproblem, because the problem has no inequality. Tolerances: the point
/// within `1e-4`, the multiplier within relative `1e-4`. A function that returns `-1` is an input error.
///
/// Regression: the equality penalty or its multiplier stays fixed to the squared formula, or one mode
/// ignores the supplied function.
#[test]
fn custom_equality_penalty_changes_the_subproblem_and_its_multiplier() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0], array![5.0])?;
    let run = |mode: PenaltyMode, equality: Option<PenaltyFunction>| -> Result<_> {
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] - 1.0]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(0, 1, 1e-6)?)?;
        let options = PenaltyOptions {
            mode,
            initial_penalty_factor: 0.5,
            equality_penalty_function: equality,
            common: ConstrainedOptions {
                max_iterations: 1,
                inner_solver: Some(ConstrainedInnerSolver::QuasiNewton(LocalOptions::default())),
                ..Default::default()
            },
            ..Default::default()
        };
        penalty_barrier(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        )
    };
    for mode in [PenaltyMode::Exterior, PenaltyMode::Barrier] {
        let quartic = PenaltyFunction::new(|h| Ok(h.mapv(|v| v.powi(4))));
        let custom = run(mode, Some(quartic))?;
        let record = &custom.history[0];
        assert!(
            (record.point[0] - 1.5).abs() <= 1e-4,
            "{mode:?}: {record:?}"
        );
        assert!(
            (record.equality_multipliers[0] - 1.0).abs() <= 1e-4,
            "{mode:?}: {record:?}"
        );
        let default = run(mode, None)?;
        let record = &default.history[0];
        assert!(
            (record.point[0] - 4.0 / 3.0).abs() <= 1e-4,
            "{mode:?}: {record:?}"
        );
        assert!(
            (record.equality_multipliers[0] - 4.0 / 3.0).abs() <= 1e-4 * 4.0 / 3.0,
            "{mode:?}: {record:?}"
        );
        let negative = PenaltyFunction::new(|h| Ok(h.mapv(|_| -1.0)));
        assert!(matches!(
            run(mode, Some(negative)),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    Ok(())
}
