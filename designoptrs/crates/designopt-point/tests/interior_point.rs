//! Check barrier decisions, qualified stationarity and feasibility restoration.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::ConstrainedOptimizationResult;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration, ConstrainedOptions,
    ConstraintJacobians, ConstraintResiduals, NonlinearConstraints, barrier::MuStrategy,
};
use designopt_point::interior_point::{
    InteriorPointDiagnostics, InteriorPointHessian, InteriorPointOptions, interior_point,
    interior_point_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

fn step(record: &ConstrainedIteration) -> &InteriorPointDiagnostics {
    match record.diagnostics.as_deref() {
        Some(ConstrainedDiagnostics::InteriorPoint(step)) => step,
        _ => panic!("Missing interior-point diagnostics"),
    }
}

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-10,
        "{actual} differs from {expected}"
    );
}

/// Analytic derivatives isolate the filter, affine probe, limited memory and admission decisions.
#[test]
fn matches_designoptpy_steps_and_counted_rows() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G120-interior-point.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let options = InteriorPointOptions {
            common: ConstrainedOptions {
                max_evaluations: case["max_evaluations"].as_u64().map(|n| n as usize),
                ..Default::default()
            },
            hessian: InteriorPointHessian::from_name(case["hessian"].as_str().unwrap()).unwrap(),
            mu_strategy: MuStrategy::from_name(case["mu_strategy"].as_str().unwrap()).unwrap(),
            memory: case["memory"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let mut rows =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] * x[0] - 1.], array![]);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2. * (x[0] - 2.)]);
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[2. * x[0]]],
                equality: Array2::zeros((0, 1)),
            })
        };
        let mut hessian =
            |_: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| {
                Ok(array![[2. + 2. * y[0]]])
            };
        let mut callbacks = ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        };
        if options.hessian == InteriorPointHessian::Exact {
            callbacks.lagrangian_hessian = Some(&mut hessian);
        }
        let result = interior_point_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
            array![0.5].view(),
            &PointBounds::new(array![-3.], array![3.])?,
            &mut constraints,
            &options,
            &mut callbacks,
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        close(result.point[0], &case["point"]);
        close(result.objective_value.unwrap(), &case["objective"]);
        let counts = &case["counts"];
        assert_eq!(counts["objective"], result.counts.objective);
        assert_eq!(counts["constraints"], result.counts.constraints);
        assert_eq!(counts["gradient"], result.counts.gradient);
        assert_eq!(counts["hessian"], result.counts.hessian);
        assert_eq!(counts["subproblems"], result.counts.subproblems);
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (record, expected) in result.history.iter().zip(history) {
            let actual = step(record);
            close(record.point[0], &expected["x"]);
            close(actual.mu, &expected["mu"]);
            close(actual.primal_step, &expected["primal_step"]);
            close(actual.dual_step, &expected["dual_step"]);
            assert_eq!(expected["acceptance"], actual.acceptance);
        }
    }
    Ok(())
}

/// A small cost error alone cannot establish a Hock-Schittkowski minimum.
#[test]
fn published_minima_and_active_sets() -> Result<()> {
    for number in [4, 18, 29, 30, 71, 72, 76, 100, 106] {
        let case = hock_schittkowski(number)?;
        let problem = &case.problem;
        let mut rows = |x: ArrayView1<'_, f64>| problem.evaluate_constraints(x);
        let mut constraints = if number == 4 {
            NonlinearConstraints::bound_only(&mut rows)
        } else {
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?
        };
        let result = interior_point(
            &mut |x: ArrayView1<'_, f64>| problem.objective(x),
            problem.initial_design.view(),
            &problem.bounds,
            &mut constraints,
            &InteriorPointOptions::default(),
            None,
        )?;
        assert!(
            result.success,
            "HS{number} {:?} at {:?}, {:?}, {:?}",
            result.status,
            result.point,
            result.barrier_kkt,
            result
                .stationarity_evidence
                .as_ref()
                .and_then(|e| e.measure)
        );
        assert!(result.stationarity_evidence.as_ref().unwrap().stationary);
        assert!(result.barrier_kkt.unwrap().scaled_error <= 1e-6);
        assert!((result.objective_value.unwrap() - case.value).abs() <= 1e-6);
        let mut active = Vec::new();
        for (name, gaps) in [
            ("lower", &result.point - problem.bounds.lower()),
            ("upper", problem.bounds.upper() - &result.point),
            ("g", -result.final_constraints.unwrap().inequality),
        ] {
            for (i, &gap) in gaps.iter().enumerate() {
                if gap.abs() <= 1e-6 {
                    active.push(format!("{name}{}", i + 1));
                }
            }
        }
        assert_eq!(active, case.active_set, "HS{number}");
    }
    Ok(())
}

/// An omitted inequality keeps its physical row and has zero multiplier in the Hessian.
#[test]
fn inactive_inequality_preserves_callback_order_and_witness() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![f64::NEG_INFINITY, x[0].powi(2) - 1.], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?.with_rejection();
    let mut hessian = |_: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| {
        assert_eq!(y.len(), 2);
        assert_eq!(y[0], 0.);
        Ok(array![[2. + 2. * y[1]]])
    };
    let result = interior_point_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
        array![0.5].view(),
        &PointBounds::new(array![-3.], array![3.])?,
        &mut constraints,
        &InteriorPointOptions::default(),
        &mut ConstrainedCallbacks {
            lagrangian_hessian: Some(&mut hessian),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success && (result.point[0] - 1.).abs() < 1e-6);
    assert!(result.counts.analytic_hessian.unwrap() > 0);
    assert_eq!(
        result.final_constraints.unwrap().inequality[0],
        f64::NEG_INFINITY
    );
    assert_eq!(
        result.stationarity_evidence.unwrap().active_inequalities,
        array![false, true]
    );
    assert!(result.history.iter().all(|record| {
        record.constraints.inequality[0] == f64::NEG_INFINITY
            && step(record).kkt.scaled_error.is_finite()
    }));
    Ok(())
}

/// A finite row that lacks a slack must stop the search before accepting its trial.
#[test]
fn newly_finite_row_keeps_the_last_accepted_design() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        let g = if x[0] < 0.5 {
            f64::NEG_INFINITY
        } else {
            x[0] - 1.
        };
        ConstraintResiduals::new(array![g], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?.with_rejection();
    let result = interior_point(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &InteriorPointOptions::default(),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success && result.point == array![0.]);
    assert_eq!(
        result.final_constraints.unwrap().inequality[0],
        f64::NEG_INFINITY
    );
    Ok(())
}

/// Duplicate equality gradients require a negative dual diagonal.
#[test]
fn dependent_equalities_converge_with_regularization() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![], array![x[0] - 1., 2. * x[0] - 2.])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = interior_point(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
        array![0.].view(),
        &PointBounds::new(array![-3.], array![3.])?,
        &mut constraints,
        &InteriorPointOptions::default(),
        None,
    )?;
    assert!(result.success && (result.point[0] - 1.).abs() < 1e-6);
    assert!(result.history.iter().any(|r| step(r).delta_c > 0.));
    Ok(())
}

/// Restoration checks violation stationarity before reporting local infeasibility.
#[test]
fn infeasible_stationary_candidate_in_restoration() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![], array![1. + (x[0] - 1.).powi(2)])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = interior_point(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
        array![0.].view(),
        &PointBounds::new(array![-3.], array![3.])?,
        &mut constraints,
        &InteriorPointOptions::default(),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!(!result.success && result.message.contains("infeasible stationary candidate"));
    assert!(result.history.iter().any(|r| step(r).restoration));
    assert!((result.point[0] - 1.).abs() < 1e-6);
    Ok(())
}

/// History suppression keeps the progress callback and its curvature evidence.
#[test]
fn callback_sees_primal_correction_without_history() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let options = InteriorPointOptions {
        common: ConstrainedOptions {
            history_limit: Some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = interior_point(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2)),
        array![1.].view(),
        &PointBounds::new(array![-2.], array![2.])?,
        &mut constraints,
        &options,
        Some(&mut |record| {
            assert!(step(record).delta_w > 0.);
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty() && result.n_iterations == 1);
    Ok(())
}

fn solve_hs(
    number: usize,
    options: &InteriorPointOptions,
) -> Result<ConstrainedOptimizationResult> {
    let problem = hock_schittkowski(number)?.problem;
    let mut rows = |x: ArrayView1<'_, f64>| problem.evaluate_constraints(x);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    interior_point(
        &mut |x: ArrayView1<'_, f64>| problem.objective(x),
        problem.initial_design.view(),
        &problem.bounds,
        &mut constraints,
        options,
        None,
    )
}

/// A failed linear program must block convergence even when a retry has some pivots left.
#[test]
fn failed_verification_blocks_convergence() -> Result<()> {
    for (number, limit) in [(71, 0), (18, 3)] {
        let mut options = InteriorPointOptions::default();
        options.stationarity.simplex_options.max_iterations = limit;
        let result = solve_hs(number, &options)?;
        assert!(result.barrier_kkt.unwrap().scaled_error <= options.tolerance);
        assert_eq!(result.status, OptimizationStatus::Stalled);
        let evidence = result.stationarity_evidence.unwrap();
        assert!(!result.success && !evidence.stationary);
        assert!(evidence.linear_program.unwrap().n_iterations <= limit);
    }
    Ok(())
}

/// A bound push requires another gradient at the original design for verification.
#[test]
fn denied_verification_keeps_accepted_design() -> Result<()> {
    let mut options = InteriorPointOptions::default();
    options.common.max_evaluations = Some(10_000);
    let reference = solve_hs(71, &options)?;
    assert!(reference.success);
    let rows = reference.counts.objective + reference.counts.constraints;
    options.common.max_evaluations = Some(rows - 1);
    let result = solve_hs(71, &options)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && result.stationarity_evidence.is_none());
    assert!(result.message.contains("stationarity"));
    assert_eq!(result.point, reference.point);
    assert!(result.counts.objective + result.counts.constraints < rows);
    Ok(())
}

/// Damped secants and affine probing must preserve the constrained optimum.
#[test]
fn adaptive_barrier_with_damped_updates() -> Result<()> {
    for hessian in [InteriorPointHessian::Bfgs, InteriorPointHessian::Lbfgs] {
        let result = solve_hs(
            71,
            &InteriorPointOptions {
                hessian,
                mu_strategy: MuStrategy::Adaptive,
                memory: 2,
                ..Default::default()
            },
        )?;
        assert!(result.success);
        assert!((result.objective_value.unwrap() - hock_schittkowski(71)?.value).abs() <= 1e-6);
        assert_eq!(result.counts.hessian, 0);
        assert!(result.counts.subproblems > result.n_iterations);
    }
    Ok(())
}

/// Rounding the step fraction or its product must not erase positive multipliers.
#[test]
fn tiny_barrier_keeps_multipliers_positive() -> Result<()> {
    for target in [1., 1.08] {
        let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
        let mut constraints = NonlinearConstraints::bound_only(&mut rows);
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2. * (x[0] - target)]);
        let mut hessian = |_: ArrayView1<'_, f64>,
                           _: ArrayView1<'_, f64>,
                           _: ArrayView1<'_, f64>| { Ok(array![[2.]]) };
        let result = interior_point_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok((x[0] - target).powi(2)),
            array![1.].view(),
            &PointBounds::new(array![0.], array![2.])?,
            &mut constraints,
            &InteriorPointOptions {
                initial_mu: 1e-20,
                ..Default::default()
            },
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                lagrangian_hessian: Some(&mut hessian),
                ..Default::default()
            },
            None,
        )?;
        assert!(result.success && result.stationarity_evidence.unwrap().stationary);
    }
    Ok(())
}
