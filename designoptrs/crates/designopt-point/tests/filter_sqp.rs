//! Filter acceptance, restoration and independent first-order verification.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration, ConstrainedOptions,
    ConstraintJacobians, ConstraintResiduals, DifferenceScheme, NonlinearConstraints,
};
use designopt_point::filter_sqp::{
    FilterSqpDiagnostics, FilterSqpOptions, filter_sqp, filter_sqp_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

fn diagnostics(record: &ConstrainedIteration) -> &FilterSqpDiagnostics {
    match record.diagnostics.as_deref() {
        Some(ConstrainedDiagnostics::FilterSqp(step)) => step,
        _ => panic!("missing filter decision"),
    }
}

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() <= 1e-14,
        "{actual} differs from {expected}"
    );
}

/// Check the stored pair, the trial decision, an interrupted observation and invalid sigma.
#[test]
fn filter_sqp_matches_designoptpy() -> Result<()> {
    let reference: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G122-filter-sqp.json")).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let options = FilterSqpOptions {
            common: ConstrainedOptions {
                max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
                max_evaluations: case["max_evaluations"].as_u64().map(|limit| limit as usize),
                ..Default::default()
            },
            violation_reduction: case["violation_reduction"].as_f64().unwrap_or(1e-5),
            sigma: case["sigma"].as_f64().unwrap_or(0.1),
            ..Default::default()
        };
        let mut rows = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![(1. - x[0]).powi(2) * (1. + x[0])], array![])
        };
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: array![[(x[0] - 1.) * (3. * x[0] + 1.)]],
                equality: Array2::zeros((0, 1)),
            })
        };
        let result = filter_sqp_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) / 2.),
            array![case["initial_design"][0].as_f64().unwrap()].view(),
            &PointBounds::new(
                array![case["lower"][0].as_f64().unwrap()],
                array![case["upper"][0].as_f64().unwrap()],
            )?,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                ..Default::default()
            },
            None,
        );
        if let Some(message) = case["error"].as_str() {
            assert!(matches!(result,Err(DesignOptError::InvalidInput(error)) if error==message));
            continue;
        }
        let result = result?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["restoration_count"], result.restoration_count);
        close(result.point[0], &case["point"][0]);
        close(result.objective_value.unwrap(), &case["objective_value"]);
        for (name, expected) in case["counts"].as_object().unwrap() {
            let (_, actual) = result
                .counts
                .named_counts()
                .find(|(key, _)| key == name)
                .unwrap();
            assert_eq!(
                expected.as_u64().unwrap() as usize,
                actual.unwrap(),
                "{name}"
            );
        }
        let entries = case["filter_entries"].as_array().unwrap();
        assert_eq!(entries.len(), result.filter_entries.len());
        for (pair, expected) in result.filter_entries.iter().zip(entries) {
            close(pair.violation, &expected[0]);
            close(pair.objective, &expected[1]);
        }
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (record, expected) in result.history.iter().zip(history) {
            let trial = diagnostics(record);
            assert_eq!(expected["step_type"], trial.step_type);
            assert_eq!(expected["accepted"], trial.accepted);
            assert_eq!(expected["filter_size"], trial.filter_size);
            close(record.point[0], &expected["point"][0]);
            close(trial.trial_point[0], &expected["trial_point"][0]);
            close(trial.trial_objective, &expected["trial_objective"]);
            close(trial.trial_violation, &expected["trial_violation"]);
            close(
                trial.predicted_reduction.unwrap(),
                &expected["predicted_reduction"],
            );
            close(trial.radius, &expected["radius"]);
            if let Some(ratio) = trial.reduction_ratio {
                close(ratio, &expected["reduction_ratio"]);
            } else {
                assert_eq!(expected["reduction_ratio"]["state"], "unavailable");
            }
        }
    }
    Ok(())
}

/// Require both first-order tests on curved equalities and active inequalities.
#[test]
fn published_minima_pass_both_checks() -> Result<()> {
    for number in [6, 8, 14, 71, 72, 76, 100, 106] {
        let case = hock_schittkowski(number)?;
        let problem = &case.problem;
        let mut rows = |x: ArrayView1<'_, f64>| problem.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let result = filter_sqp(
            &mut |x: ArrayView1<'_, f64>| problem.objective(x),
            problem.initial_design.view(),
            &problem.bounds,
            &mut constraints,
            &FilterSqpOptions::default(),
            None,
        )?;
        assert!(
            result.success,
            "HS{number} after {} trials at {:?}: {:?} {}",
            result.n_iterations, result.point, result.status, result.message
        );
        // HS8 has a constant objective even far from either equality.
        assert!(
            problem
                .evaluate_constraints(result.point.view())?
                .violation()
                <= 1e-6
        );
        assert!((result.objective_value.unwrap() - case.value).abs() <= 1e-6);
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|d| d.abs() < 5e-5)
        );
        assert!(result.stationarity_evidence.unwrap().stationary);
        let kkt = result.filter_sqp_kkt.unwrap();
        let mut active = Vec::new();
        for (prefix, multipliers) in [
            ("lower", &kkt.lower_multipliers),
            ("upper", &kkt.upper_multipliers),
            ("g", &kkt.inequality_multipliers),
        ] {
            for (i, &value) in multipliers.iter().enumerate() {
                if value > 1e-6 {
                    active.push(format!("{prefix}{}", i + 1));
                }
            }
        }
        assert_eq!(active, case.active_set, "HS{number}");
        assert!(
            [
                kkt.primal_residual,
                kkt.stationarity_residual,
                kkt.dual_residual,
                kkt.complementarity_residual
            ]
            .iter()
            .all(|&r| r <= FilterSqpOptions::default().tolerance)
        );
    }
    Ok(())
}

/// A stopped trial still reports diagnostics without retaining a history.
#[test]
fn callback_stops_before_the_next_model() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.75], array![]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let options = FilterSqpOptions {
        common: ConstrainedOptions {
            history_limit: Some(0),
            ..Default::default()
        },
        retain_evaluations: false,
        retain_derivatives: false,
        ..Default::default()
    };
    let result = filter_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
        array![0.].view(),
        &PointBounds::new(array![0.], array![1.])?,
        &mut constraints,
        &options,
        Some(&mut |record| {
            let step = diagnostics(record);
            assert!(step.accepted && step.evaluation.is_none() && record.linearization.is_none());
            assert_eq!(record.counts.gradient, 1);
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(
        result.history.is_empty() && result.n_iterations == 1 && result.filter_sqp_kkt.is_none()
    );
    Ok(())
}

/// A trust face cannot certify stationarity and a poor prediction halves the radius.
#[test]
fn rejection_keeps_the_observation() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let result = filter_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(50. * (x[0] - 0.25).powi(2)),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &FilterSqpOptions::default(),
        None,
    )?;
    assert!(result.success && (result.point[0] - 0.25).abs() < 1e-8);
    let first = diagnostics(&result.history[0]);
    assert!(!first.accepted && first.reduction_ratio.unwrap() < 0.);
    assert!((first.kkt.as_ref().unwrap().stationarity_residual - 25.).abs() < 1e-6);
    assert_eq!(result.history[0].point, array![0.]);
    assert_eq!(diagnostics(&result.history[1]).radius, first.radius / 2.);
    Ok(())
}

/// An equality outside the box needs restoration even when it increases the objective.
#[test]
fn restoration_closes_an_equality_gap() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0] - 3.]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = filter_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &FilterSqpOptions::default(),
        None,
    )?;
    assert!(
        result.success && (result.point[0] - 3.).abs() < 1e-6,
        "{}",
        result.message
    );
    let first = diagnostics(&result.history[0]);
    assert_eq!(first.step_type, "restoration");
    assert!(first.accepted && first.trial_violation < 3. && first.trial_objective > 0.);
    assert!(result.restoration_count > 0);
    assert!((result.filter_sqp_kkt.unwrap().equality_multipliers[0] + 1.).abs() < 1e-7);
    Ok(())
}

/// A missing normal at the origin does not rule out feasible designs on either side.
#[test]
fn failed_restoration_is_local() -> Result<()> {
    let mut rows =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x[0].powi(2) - 1.]);
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = filter_sqp(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0]),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &FilterSqpOptions::default(),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    assert!(result.restoration_count > 0 && !result.success);
    Ok(())
}

/// A one-sided derivative can fit the budget when the independent central check cannot.
#[test]
fn verification_denial_prevents_success() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let options = FilterSqpOptions {
        common: ConstrainedOptions {
            max_evaluations: Some(3),
            difference_scheme: DifferenceScheme::OneSided,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = filter_sqp(
        &mut |_: ArrayView1<'_, f64>| Ok(0.),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(result.filter_sqp_kkt.is_some() && result.stationarity_evidence.is_none());
    assert!(!result.success && result.counts.gradient == 1);
    Ok(())
}
