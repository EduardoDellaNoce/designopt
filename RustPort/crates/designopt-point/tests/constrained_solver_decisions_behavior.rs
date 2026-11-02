//! Protect constrained-solver decisions with small analytic problems.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::*;
use designopt_point::programming::{ActiveSetOptions, QuadraticProgram, solve_quadratic_program};
use designopt_point::{LineSearchResult, Objective, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

/// Return the unchanged inner design without model probes or an optimality claim.
fn frozen_inner(
    _objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    _bounds: &PointBounds,
    _budget: Option<usize>,
) -> Result<CustomInnerResult> {
    Ok(CustomInnerResult {
        point: point.to_owned(),
        status: OptimizationStatus::MaxIterations,
        n_iterations: Some(0),
        message: "Frozen inner fixture.".into(),
    })
}

/// A narrow box does not reduce the gradient-unit stationarity measure.
#[test]
fn narrow_bounds_do_not_hide_feasible_descent() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1e-8])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut residuals = |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = PenaltyOptions {
        common: ConstrainedOptions {
            max_iterations: 2,
            stationarity: StationarityOptions {
                tolerance: Some(1e-6),
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let result = penalty_barrier_with_callbacks(
        &mut objective,
        array![2.5e-9].view(),
        &bounds,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            inner_optimizer: Some(&mut frozen_inner),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Stalled);
    assert!(!result.success);
    assert!((result.stationarity.unwrap() - 1.0).abs() < 1e-8);
    let al = augmented_lagrangian_with_callbacks(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &AugmentedLagrangianOptions {
            common: ConstrainedOptions {
                max_iterations: 2,
                ..Default::default()
            },
            ..Default::default()
        },
        &mut ConstrainedCallbacks {
            inner_optimizer: Some(&mut frozen_inner),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(al.status, OptimizationStatus::MaxIterations);
    assert!((al.stationarity.unwrap() - 1.0).abs() < 1e-8);
    assert_eq!(al.stationarity_threshold, Some(1e-5));
    Ok(())
}

/// Logarithmic and inverse barriers continue until their gap passes, even at an unchanged design.
#[test]
fn barrier_continuation_waits_for_its_duality_gap() -> Result<()> {
    for (mode, barrier_function) in [
        (PenaltyMode::Exterior, None),
        (PenaltyMode::Barrier, None),
        (
            PenaltyMode::Barrier,
            Some(PenaltyFunction::inverse_barrier()),
        ),
    ] {
        let bounds = PointBounds::new(array![0.0], array![3.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(0.1 * (x[0] - 2.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let options = PenaltyOptions {
            mode,
            barrier_function,
            common: ConstrainedOptions {
                max_iterations: 30,
                stationarity: StationarityOptions {
                    verify: false,
                    ..Default::default()
                },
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
                inner_optimizer: Some(&mut frozen_inner),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::Converged);
        if mode == PenaltyMode::Exterior {
            assert_eq!(result.n_iterations, 2);
            assert!(result.history.last().unwrap().duality_gap.is_none());
        } else {
            assert_eq!(result.n_iterations, 21);
            assert!(
                (result.history.last().unwrap().duality_gap.unwrap() - 2.0_f64.powi(-20)).abs()
                    < 1e-12
            );
        }
    }
    Ok(())
}

/// Elastic SLP can restore an equality outside its first move box and report impossible residuals.
#[test]
fn elastic_slp_restores_distant_equalities_and_stops_impossible_zero_steps() -> Result<()> {
    for impossible in [false, true] {
        let bounds = PointBounds::new(array![0.0], array![3.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
        let mut residuals = |x: ArrayView1<'_, f64>| {
            if impossible {
                ConstraintResiduals::new(array![1.0], array![])
            } else {
                ConstraintResiduals::new(array![], array![x[0] - 2.0])
            }
        };
        let tolerances = if impossible {
            ConstraintTolerances::uniform(1, 0, 1e-6)?
        } else {
            ConstraintTolerances::uniform(0, 1, 1e-6)?
        };
        let mut constraints = NonlinearConstraints::new(&mut residuals, tolerances)?;
        let result = sequential_linear_programming(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &SequentialOptions::default(),
            None,
        )?;
        if impossible {
            assert_eq!(result.status, OptimizationStatus::Infeasible);
            assert!(!result.success);
        } else {
            assert_eq!(result.status, OptimizationStatus::Converged);
            assert!((result.point[0] - 2.0).abs() < 1e-8);
            assert!(
                result
                    .history
                    .iter()
                    .any(|r| r.slp.as_ref().is_some_and(|s| s.penalty_weight > 1.0))
            );
        }
    }
    Ok(())
}

/// An explicitly rejected SQP search keeps the physical design and records a zero step.
#[test]
fn rejected_sqp_search_keeps_its_endpoint_and_row_weight() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut reject = |_merit: &mut dyn Objective,
                      _x: ArrayView1<'_, f64>,
                      _d: ArrayView1<'_, f64>,
                      maximum: f64| {
        Ok(LineSearchResult {
            step_size: maximum,
            converged: false,
            n_trials: 0,
            iterations: Vec::new(),
        })
    };
    let result = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        array![0.25].view(),
        &bounds,
        &mut constraints,
        &SequentialOptions::default(),
        &mut ConstrainedCallbacks {
            line_search: Some(&mut reject),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    assert_eq!(result.point, array![0.25]);
    let record = result.history[0].sqp.as_ref().unwrap();
    assert_eq!(record.step_size, 0.0);
    assert!((record.inequality_weights[0] - 4.0).abs() < 1e-4);
    Ok(())
}

/// QP work limits and unbounded models are retained step-computation failures, not outer budget stops.
#[test]
fn failed_sqp_models_retain_their_original_evidence() -> Result<()> {
    for (inner, outer) in [
        (
            OptimizationStatus::MaxIterations,
            OptimizationStatus::NumericalError,
        ),
        (
            OptimizationStatus::Unbounded,
            OptimizationStatus::NumericalError,
        ),
        (
            OptimizationStatus::Infeasible,
            OptimizationStatus::NoFeasibleStep,
        ),
    ] {
        let bounds = PointBounds::new(array![0.0], array![3.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut failed =
            |program: &QuadraticProgram, start: ArrayView1<'_, f64>, options: &ActiveSetOptions| {
                let mut result = solve_quadratic_program(program, start, options)?;
                result.status = inner;
                result.success = false;
                Ok(result)
            };
        let result = sequential_quadratic_programming_with_callbacks(
            &mut objective,
            array![0.25].view(),
            &bounds,
            &mut constraints,
            &SequentialOptions::default(),
            &mut ConstrainedCallbacks {
                quadratic_solver: Some(&mut failed),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, outer);
        assert_eq!(result.n_iterations, 0);
        assert_eq!(result.point, array![0.25]);
        assert_eq!(result.subproblem_failure.unwrap().status, inner);
        assert!(!result.success);
    }
    Ok(())
}

/// The regularized MMA model reaches an interior optimum and remains solvable for an impossible constraint.
#[test]
fn mma_regularization_and_artificial_variables_preserve_physical_signals() -> Result<()> {
    for impossible in [false, true] {
        let bounds = PointBounds::new(array![0.0], array![1.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| {
            Ok(if impossible {
                x[0] * x[0]
            } else {
                (x[0] - 0.3).powi(2)
            })
        };
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![if impossible { 1.0 } else { x[0] - 0.9 }], array![])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut options = MovingAsymptotesOptions::default();
        if impossible {
            options.common.max_iterations = 5;
        }
        let initial = if impossible { 0.5 } else { 0.8 };
        let result = method_of_moving_asymptotes(
            &mut objective,
            array![initial].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        )?;
        if impossible {
            assert_eq!(result.status, OptimizationStatus::MaxIterations);
            assert_eq!(result.feasible, Some(false));
            assert!(result.objective_value.unwrap() < 0.25);
            assert!(
                result
                    .history
                    .last()
                    .unwrap()
                    .approximation_result
                    .as_ref()
                    .unwrap()
                    .artificial_variables[0]
                    > 1.0
            );
        } else {
            assert_eq!(result.status, OptimizationStatus::Converged);
            assert!((result.point[0] - 0.3).abs() < 1e-4);
            assert!(result.objective_value.unwrap() < 1e-8);
        }
    }
    Ok(())
}

/// Finite asymptote clamps apply on iteration one; fixed designs avoid derivative providers entirely.
#[test]
fn mma_clamps_initial_poles_and_skips_fixed_coordinate_derivatives() -> Result<()> {
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.3).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.9], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = MovingAsymptotesOptions {
        initial_asymptote_fraction: 5.0,
        asymptote_distance_bounds: (0.01, 1.0),
        common: ConstrainedOptions {
            max_iterations: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = method_of_moving_asymptotes(
        &mut objective,
        array![0.8].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    let poles = result.history[0].moving_asymptotes.as_ref().unwrap();
    assert!((poles.lower_poles[0] + 0.2).abs() < 1e-15);
    assert!((poles.upper_poles[0] - 1.8).abs() < 1e-15);
    let fixed = PointBounds::new(array![0.8], array![0.8])?;
    let mut forbidden = |_x: ArrayView1<'_, f64>| -> Result<ndarray::Array1<f64>> {
        panic!("fixed MMA invoked a derivative")
    };
    let fixed_result = method_of_moving_asymptotes_with_callbacks(
        &mut objective,
        array![0.8].view(),
        &fixed,
        &mut constraints,
        &MovingAsymptotesOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut forbidden),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(fixed_result.n_iterations, 1);
    assert_eq!(fixed_result.counts.gradient, 0);
    assert_eq!(fixed_result.counts.subproblems, 0);
    assert!(fixed_result.history[0].approximation_result.is_none());
    Ok(())
}

/// A denied initial residual keeps charged objective work without inventing physical feasibility.
#[test]
fn initial_channel_denial_preserves_only_the_applicable_partial_scalar() -> Result<()> {
    for method in 0..5 {
        let bounds = PointBounds::new(array![-1.0], array![1.0])?;
        let mut objective = |_x: ArrayView1<'_, f64>| Ok(7.0);
        let mut forbidden = |_x: ArrayView1<'_, f64>| -> Result<ConstraintResiduals> {
            panic!("one-row limit must deny the initial residual callback")
        };
        let mut constraints =
            NonlinearConstraints::new(&mut forbidden, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let common = ConstrainedOptions {
            max_evaluations: Some(1),
            ..Default::default()
        };
        let result = match method {
            0 => penalty_barrier(
                &mut objective,
                array![0.0].view(),
                &bounds,
                &mut constraints,
                &PenaltyOptions {
                    common,
                    ..Default::default()
                },
                None,
            )?,
            1 => augmented_lagrangian(
                &mut objective,
                array![0.0].view(),
                &bounds,
                &mut constraints,
                &AugmentedLagrangianOptions {
                    common,
                    ..Default::default()
                },
                None,
            )?,
            2 => sequential_linear_programming(
                &mut objective,
                array![0.0].view(),
                &bounds,
                &mut constraints,
                &SequentialOptions {
                    common,
                    ..Default::default()
                },
                None,
            )?,
            3 => sequential_quadratic_programming(
                &mut objective,
                array![0.0].view(),
                &bounds,
                &mut constraints,
                &SequentialOptions {
                    common,
                    ..Default::default()
                },
                None,
            )?,
            _ => method_of_moving_asymptotes(
                &mut objective,
                array![0.0].view(),
                &bounds,
                &mut constraints,
                &MovingAsymptotesOptions {
                    common,
                    ..Default::default()
                },
                None,
            )?,
        };
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(result.counts.objective, 1);
        assert_eq!(result.counts.constraints, 0);
        assert_eq!(
            result.objective_value,
            if method < 2 { None } else { Some(7.0) }
        );
        assert!(result.feasible.is_none() && result.final_constraints.is_none());
        assert!(!result.success && !result.final_checked);
        assert!(result.observation_witness.is_none());
    }
    Ok(())
}

/// Numerical objective probes are one admitted stencil before the later constraint stencil.
#[test]
fn derivative_channel_batches_keep_charged_objectives_after_constraint_denial() -> Result<()> {
    for limit in [3, 4] {
        let bounds = PointBounds::new(array![-1.0], array![1.0])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
        let mut residuals =
            |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let result = sequential_linear_programming(
            &mut objective,
            array![0.25].view(),
            &bounds,
            &mut constraints,
            &SequentialOptions {
                common: ConstrainedOptions {
                    max_evaluations: Some(limit),
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(result.counts.objective, if limit == 3 { 1 } else { 3 });
        assert_eq!(result.counts.constraints, 1);
        assert_eq!(result.point, array![0.25]);
        assert_eq!(result.objective_value, Some(0.0625));
        assert_eq!(result.feasible, Some(true));
    }
    Ok(())
}
