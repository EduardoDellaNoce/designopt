//! Check trust-region step components and the independent convergence tests.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration, ConstrainedOptions,
    ConstraintJacobians, ConstraintResiduals, NonlinearConstraints, barrier::MuStrategy,
};
use designopt_point::trust_region_sqp::{
    TrustRegionSqpDiagnostics, TrustRegionSqpHessian, TrustRegionSqpOptions, trust_region_sqp,
    trust_region_sqp_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

fn step(record: &ConstrainedIteration) -> &TrustRegionSqpDiagnostics {
    match record.diagnostics.as_deref() {
        Some(ConstrainedDiagnostics::TrustRegionSqp(step)) => step,
        _ => panic!("Missing trust-region SQP diagnostics"),
    }
}

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-12,
        "{actual} differs from {expected}"
    );
}

fn check_pair(actual: &ndarray::Array1<f64>, expected: &Value) {
    assert_eq!(actual.len(), 2);
    close(actual[0], &expected[0]);
    close(actual[1], &expected[1]);
}

/// The split shares one trust radius. A denied observation must preserve the previous design.
#[test]
fn matches_designoptpy_steps_and_counted_rows() -> Result<()> {
    let reference: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G121-trust-region-sqp.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let mut options = TrustRegionSqpOptions {
            initial_radius: case["initial_radius"].as_f64().unwrap(),
            ..Default::default()
        };
        options.common.max_evaluations = case["max_evaluations"].as_u64().map(|n| n as usize);
        let mut rows =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[1] - 3.]);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2. * (x[0] - 6.), 2. * x[1]]);
        let mut jacobian = |_: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: Array2::zeros((0, 2)),
                equality: array![[0., 1.]],
            })
        };
        let mut hessian =
            |_: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>| {
                Ok(array![[2., 0.], [0., 2.]])
            };
        let result = trust_region_sqp_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 6.).powi(2) + x[1].powi(2)),
            array![0., 0.].view(),
            &PointBounds::unbounded(2)?,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                lagrangian_hessian: Some(&mut hessian),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        check_pair(&result.point, &case["point"]);
        close(result.radius.unwrap(), &case["radius"]);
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
            let t = step(record);
            assert_eq!(expected["accepted"], t.accepted);
            close(t.radius, &expected["radius"]);
            check_pair(&t.normal_step, &expected["normal_step"]);
            check_pair(&t.tangential_step, &expected["tangential_step"]);
            close(t.predicted_reduction, &expected["predicted_reduction"]);
            close(t.reduction_ratio.unwrap(), &expected["reduction_ratio"]);
        }
    }
    Ok(())
}

/// Every published minimum needs the active set and first-order evidence.
#[test]
fn published_minima_and_active_sets() -> Result<()> {
    for number in [15, 71, 72, 76, 100, 106, 18] {
        let case = hock_schittkowski(number)?;
        let problem = &case.problem;
        let mut rows = |x: ArrayView1<'_, f64>| problem.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut options = TrustRegionSqpOptions::default();
        // HS15 has a bound gap near 1e-12. Shift all three probes inward
        // together so a clipped probe cannot amplify roundoff.
        if number == 15 {
            options.gradient_relative_points = Some(array![-1.0, 0.0, 1.0]);
            options.jacobian_relative_points = Some(array![-1.0, 0.0, 1.0]);
        }
        // HS18 needs stricter pivot tests for an independently qualified direction program.
        if number == 18 {
            options.stationarity.simplex_options.feasibility_tolerance = 1e-11;
            options.stationarity.simplex_options.optimality_tolerance = 1e-11;
        }
        let result = trust_region_sqp(
            &mut |x: ArrayView1<'_, f64>| problem.objective(x),
            problem.initial_design.view(),
            &problem.bounds,
            &mut constraints,
            &options,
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
                .map(|e| (e.measure, e.linear_program.as_ref().map(|lp| lp.status)))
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

/// An inactive inequality keeps its witness with or without a finite neighbor.
#[test]
fn inactive_inequality_preserves_the_physical_rows() -> Result<()> {
    for (limited, minimum) in [(false, 2.), (true, 1.)] {
        let mut rows = |x: ArrayView1<'_, f64>| {
            let g = if limited {
                x[0] - 1.
            } else {
                f64::NEG_INFINITY
            };
            ConstraintResiduals::new(array![f64::NEG_INFINITY, g], array![])
        };
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?.with_rejection();
        let result = trust_region_sqp(
            &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
            array![0.].view(),
            &PointBounds::unbounded(1)?,
            &mut constraints,
            &TrustRegionSqpOptions::default(),
            None,
        )?;
        assert!(result.success && (result.point[0] - minimum).abs() < 1e-6);
        assert_eq!(
            result.final_constraints.unwrap().inequality[0],
            f64::NEG_INFINITY
        );
        assert_eq!(
            result.stationarity_evidence.unwrap().active_inequalities,
            array![false, limited]
        );
        assert!(result.history.iter().all(|record| {
            record.constraints.inequality[0] == f64::NEG_INFINITY
                && step(record).scale.iter().all(|v| v.is_finite())
        }));
    }
    Ok(())
}

/// A trial cannot ignore a newly finite inequality missing from the slack model.
#[test]
fn inactive_row_becoming_finite_stops_before_acceptance() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        let g = if x[0] < 0.5 { f64::NEG_INFINITY } else { 1. };
        ConstraintResiduals::new(array![g], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?.with_rejection();
    let result = trust_region_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &TrustRegionSqpOptions::default(),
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

/// Rank-deficient equalities can require a pure normal step against the objective.
#[test]
fn normal_step_can_raise_the_objective() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![], array![x[0] - 2., 2. * x[0] - 4.])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = trust_region_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &TrustRegionSqpOptions::default(),
        None,
    )?;
    assert!(result.success && (result.point[0] - 2.).abs() < 1e-6);
    let first = step(&result.history[0]);
    assert!(first.accepted && (first.normal_step[0] - 0.8 * first.radius).abs() < 1e-8);
    assert!(
        result
            .history
            .iter()
            .all(|record| step(record).tangential_step[0] == 0.)
    );
    Ok(())
}

/// Adaptive barrier probes must preserve feasibility with either secant model.
#[test]
fn secant_models_with_probing() -> Result<()> {
    let case = hock_schittkowski(71)?;
    let p = &case.problem;
    for hessian in [TrustRegionSqpHessian::Sr1, TrustRegionSqpHessian::Bfgs] {
        let options = TrustRegionSqpOptions {
            hessian,
            mu_strategy: MuStrategy::Adaptive,
            ..Default::default()
        };
        let mut rows = |x: ArrayView1<'_, f64>| p.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let result = trust_region_sqp(
            &mut |x: ArrayView1<'_, f64>| p.objective(x),
            p.initial_design.view(),
            &p.bounds,
            &mut constraints,
            &options,
            None,
        )?;
        assert!(
            result.success,
            "{hessian:?} {:?} {:?} {:?}",
            result.status, result.point, result.barrier_kkt
        );
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-6);
        assert_eq!(result.counts.hessian, 0);
        assert!(result.counts.subproblems > result.n_iterations);
    }
    Ok(())
}

/// A failed independent linear program must block an otherwise converged result.
#[test]
fn stationarity_requires_an_optimal_direction_program() -> Result<()> {
    let case = hock_schittkowski(71)?;
    let p = &case.problem;
    let mut options = TrustRegionSqpOptions::default();
    options.stationarity.simplex_options.max_iterations = 0;
    let mut rows = |x: ArrayView1<'_, f64>| p.evaluate_constraints(x);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = trust_region_sqp(
        &mut |x: ArrayView1<'_, f64>| p.objective(x),
        p.initial_design.view(),
        &p.bounds,
        &mut constraints,
        &options,
        None,
    )?;
    assert!(result.barrier_kkt.unwrap().scaled_error <= options.tolerance);
    assert_eq!(result.status, OptimizationStatus::Stalled);
    assert!(!result.success && !result.stationarity_evidence.unwrap().stationary);
    Ok(())
}

/// The squared violation must be stationary before reporting local infeasibility.
#[test]
fn infeasible_stationary_candidate() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![], array![1. + (x[0] - 1.).powi(2)])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = trust_region_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
        array![0.].view(),
        &PointBounds::new(array![-3.], array![3.])?,
        &mut constraints,
        &TrustRegionSqpOptions::default(),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!(!result.success && result.message.contains("infeasible stationary candidate"));
    assert!((result.point[0] - 1.).abs() < 1e-6);
    Ok(())
}

/// History suppression keeps the progress callback and its step evidence.
#[test]
fn callback_observes_tangent_without_history() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let options = TrustRegionSqpOptions {
        common: ConstrainedOptions {
            history_limit: Some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = trust_region_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2)),
        array![1.].view(),
        &PointBounds::new(array![-2.], array![2.])?,
        &mut constraints,
        &options,
        Some(&mut |record| {
            assert!(step(record).tangential_step[0] > 0.);
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(result.history.is_empty() && result.n_iterations == 1);
    Ok(())
}
