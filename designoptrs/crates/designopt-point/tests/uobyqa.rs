//! Check complete quadratic interpolation and the resolution test in UOBYQA.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::uobyqa::{UobyqaIteration, UobyqaOptions, uobyqa};
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds, RowBatchObjective};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() <= 5e-14,
        "{actual} differs from {expected}"
    );
}

fn check_vector(actual: ArrayView1<'_, f64>, expected: &Value) {
    let entries = expected.as_array().unwrap();
    assert_eq!(actual.len(), entries.len());
    for (&x, target) in actual.iter().zip(entries) {
        close(x, target);
    }
}

fn check_matrix(actual: &Array2<f64>, expected: &Value) {
    let rows = expected.as_array().unwrap();
    assert_eq!(actual.nrows(), rows.len());
    for (row, target) in actual.rows().into_iter().zip(rows) {
        check_vector(row, target);
    }
}

/// Check mixed curvature, replacement scores, resolution changes and a partial initial set.
#[test]
fn uobyqa_decisions_match_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G116-uobyqa.json")).unwrap();
    for case in data["cases"].as_array().unwrap() {
        let options = &case["options"];
        let controls = UobyqaOptions {
            initial_radius: options["initial_radius"].as_f64().unwrap(),
            final_radius: options["final_radius"].as_f64().unwrap(),
            max_iterations: options["max_iterations"].as_u64().unwrap() as usize,
            max_evaluations: options["max_evaluations"].as_u64().unwrap() as usize,
            retain_model: options["retain_model"].as_bool().unwrap(),
            ..Default::default()
        };
        if let Some(expected) = case["error"].as_str() {
            let Err(DesignOptError::InvalidInput(message)) = controls.validate() else {
                panic!("an unreachable final radius must fail validation")
            };
            assert_eq!(message, expected);
            continue;
        }
        let initial = Array1::from_iter(
            case["initial_design"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap()),
        );
        let mut observed = 0;
        let mut cost = RowBatchObjective::new(|rows: ArrayView2<'_, f64>| {
            observed += rows.nrows();
            Ok(rows.map_axis(ndarray::Axis(1), |x| {
                x.dot(&x) - if x.len() == 2 { x[0] * x[1] } else { 0.0 }
            }))
        });
        let mut problem = PointProblem::new(
            &mut cost,
            PointBounds::unbounded(initial.len())?,
            initial.view(),
        );
        let result = uobyqa(&mut problem, &controls, None)?;
        assert_eq!(result.initial_point, initial);
        assert_eq!(observed, result.counts.objective);
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["feasible"].as_bool(), result.feasible);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(result.constraint_violation, Some(0.0));
        check_vector(result.point.view(), &case["point"]);
        close(result.objective_value.unwrap(), &case["objective_value"]);
        close(
            result.initial_objective_value.unwrap(),
            &case["initial_objective_value"],
        );
        let counts = &case["counts"];
        assert_eq!(counts["objective"], result.counts.objective);
        assert_eq!(counts["objective_batches"], result.counts.objective_batches);
        assert_eq!(counts["gradient"], result.counts.gradient);
        assert_eq!(counts["hessian"], result.counts.hessian);
        assert_eq!(counts["subproblems"], result.counts.subproblems);
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (record, expected) in result.history.iter().zip(history) {
            assert_eq!(expected["iteration"], record.iteration);
            assert_eq!(expected["step_kind"], record.step_kind);
            close(record.radius, &expected["radius"]);
            close(record.trust_radius, &expected["trust_radius"]);
            check_vector(record.point.view(), &expected["point"]);
            if let Some(point) = &record.trial_point {
                check_vector(point.view(), &expected["trial_point"]);
            } else {
                assert_eq!(expected["trial_point"]["state"], "unavailable");
            }
            if let Some(i) = record.replaced_index {
                assert_eq!(expected["replaced_index"], i);
            } else {
                assert_eq!(expected["replaced_index"]["state"], "unavailable");
            }
            for (field, value) in [
                ("reduction_ratio", record.reduction_ratio),
                ("denominator", record.denominator),
            ] {
                if let Some(x) = value {
                    close(x, &expected[field]);
                } else {
                    assert_eq!(expected[field]["state"], "unavailable");
                }
            }
            if record.iteration == 1 {
                check_matrix(
                    record.interpolation_points.as_ref().unwrap(),
                    &expected["interpolation_points"],
                );
                check_vector(
                    record.interpolation_values.as_ref().unwrap().view(),
                    &expected["interpolation_values"],
                );
                check_vector(
                    record.model_gradient.as_ref().unwrap().view(),
                    &expected["model_gradient"],
                );
                check_matrix(
                    record.model_hessian.as_ref().unwrap(),
                    &expected["model_hessian"],
                );
            }
        }
    }
    Ok(())
}

/// A failed trial on the trust boundary must still allow progress to the final resolution.
#[test]
fn reaches_published_rosenbrock_beale_and_helical_valley_minima() -> Result<()> {
    for number in [1, 5, 7] {
        let case = more_garbow_hillstrom(number)?;
        let mut cost = |x: ArrayView1<'_, f64>| case.problem.objective(x);
        let mut problem = PointProblem::new(
            &mut cost,
            PointBounds::unbounded(case.design.len())?,
            case.problem.initial_design.view(),
        );
        let options = UobyqaOptions::default();
        let result = uobyqa(&mut problem, &options, None)?;
        assert_eq!(
            result.status,
            OptimizationStatus::Converged,
            "{}: {}",
            case.problem.name,
            result.message
        );
        assert!(result.success);
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-10);
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|v| v.abs() < 1e-5)
        );
        let last = result.history.last().unwrap();
        assert_eq!(last.radius, options.final_radius);
        assert!(last.interpolation_points.is_none());
    }
    Ok(())
}

/// The budget guards both the first sample and the distinct short trial at the final radius.
#[test]
fn interrupted_observations_cannot_support_convergence() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(1)?, array![0.25].view());
    let options = UobyqaOptions {
        final_radius: 1.0,
        ..Default::default()
    };
    problem.evaluation_budget = EvaluationBudget { total: Some(0) };
    let denied = uobyqa(&mut problem, &options, None)?;
    assert_eq!(denied.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(denied.counts.objective, 0);
    assert!(denied.objective_value.is_none() && denied.feasible.is_none() && !denied.success);

    problem.evaluation_budget.total = Some(3);
    let partial = uobyqa(&mut problem, &options, None)?;
    assert_eq!(partial.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(partial.objective_value, Some(0.25_f64.powi(2)));
    assert_eq!(partial.counts.subproblems, 1);
    assert_eq!(partial.n_iterations, 0);
    assert!(!partial.success);
    Ok(())
}

/// A callback sees all decisions and can stop the run before the final convergence verdict.
#[test]
fn callback_precedes_convergence_without_retained_history() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(1)?, array![0.25].view());
    let options = UobyqaOptions {
        retain_history: false,
        ..Default::default()
    };
    let mut seen = 0;
    let mut stop = |row: &UobyqaIteration| {
        seen += 1;
        assert_eq!(row.iteration, seen);
        assert!(row.counts.objective >= 3 && row.elapsed_seconds >= 0.0);
        row.step_kind == "converged"
    };
    let result = uobyqa(&mut problem, &options, Some(&mut stop))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, seen);
    assert!(seen > 1 && result.history.is_empty() && !result.success);
    Ok(())
}

/// Rounding and out-of-range curvature must stop before an unreliable model is used.
#[test]
fn unavailable_models_do_not_claim_success() -> Result<()> {
    let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut problem = PointProblem::new(&mut cost, PointBounds::unbounded(1)?, array![1e16].view());
    let rounded = uobyqa(&mut problem, &Default::default(), None)?;
    assert_eq!(rounded.status, OptimizationStatus::NoRepresentableProgress);
    assert!(!rounded.success);
    let mut steep = |x: ArrayView1<'_, f64>| Ok(1e308 * x[0].abs());
    let mut problem = PointProblem::new(&mut steep, PointBounds::unbounded(1)?, array![0.].view());
    let failed = uobyqa(&mut problem, &Default::default(), None)?;
    assert_eq!(failed.status, OptimizationStatus::NumericalError);
    assert!(!failed.success);
    Ok(())
}

/// Unsupported domains and invalid radii must fail before any callback.
#[test]
fn invalid_options_and_problems_are_rejected_before_sampling() -> Result<()> {
    let mut unexpected = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("no samples expected") };
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let mut problem = PointProblem::new(
        &mut unexpected,
        PointBounds::unbounded(1)?,
        array![0.].view(),
    );
    let options = UobyqaOptions {
        initial_radius: f64::INFINITY,
        ..Default::default()
    };
    assert!(matches!(
        uobyqa(&mut problem, &options, None),
        Err(DesignOptError::InvalidInput(_))
    ));
    problem.integer_variables.push(0);
    assert!(matches!(
        uobyqa(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    problem.integer_variables.clear();
    problem.bounds = PointBounds::new(array![f64::NEG_INFINITY], array![1.])?;
    assert!(matches!(
        uobyqa(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    problem.bounds = PointBounds::unbounded(1)?;
    problem.constraints = Some(&mut source);
    assert!(matches!(
        uobyqa(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    Ok(())
}
