//! Check NEWUOA curvature, local resolution and objective row accounting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::newuoa::{NewuoaIteration, NewuoaOptions, newuoa};
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-10,
        "{actual} differs from {expected}"
    );
}

/// The same trust and geometry steps as DesignOptPy keep both diagonal curvatures.
#[test]
fn minimum_change_matches_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G117-newuoa.json")).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2) + 3. * (x[1] - 1.).powi(2));
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::unbounded(2)?,
        array![0., 0.].view(),
    );
    let options = NewuoaOptions {
        max_iterations: data["options"]["max_iterations"].as_u64().unwrap() as usize,
        retain_model: data["options"]["retain_model"].as_bool().unwrap(),
        ..Default::default()
    };
    let result = newuoa(&mut problem, &options, None)?;
    assert_eq!(data["status"], result.status.as_str());
    assert_eq!(data["success"], result.success);
    assert_eq!(data["feasible"].as_bool(), result.feasible);
    assert_eq!(data["objective"], result.counts.objective);
    assert_eq!(data["subproblems"], result.counts.subproblems);
    let history = data["history"].as_array().unwrap();
    assert_eq!(history.len(), result.history.len());
    for (record, expected) in result.history.iter().zip(history) {
        assert_eq!(expected["step_kind"], record.step_kind);
        assert_eq!(expected["replaced_index"], record.replaced_index.unwrap());
        close(record.objective_value, &expected["objective_value"]);
        close(
            record.trial_objective_value.unwrap(),
            &expected["trial_objective_value"],
        );
        close(record.radius, &expected["radius"]);
        close(record.trust_radius, &expected["trust_radius"]);
        close(record.denominator.unwrap(), &expected["denominator"]);
        if expected["reduction_ratio"].is_null() {
            assert_eq!(record.reduction_ratio, None);
        } else {
            close(
                record.reduction_ratio.unwrap(),
                &expected["reduction_ratio"],
            );
        }
        let hessian = record.model_hessian.as_ref().unwrap();
        for i in 0..2 {
            close(record.point[i], &expected["point"][i]);
            close(
                record.trial_point.as_ref().unwrap()[i],
                &expected["trial_point"][i],
            );
            for j in 0..2 {
                close(hessian[[i, j]], &expected["model_hessian"][i][j]);
            }
        }
        let points = record.interpolation_points.as_ref().unwrap();
        let values = record.interpolation_values.as_ref().unwrap();
        let gradient = record.model_gradient.as_ref().unwrap();
        assert_eq!(points.dim(), (5, 2));
        for (point, &value) in points.rows().into_iter().zip(values) {
            let step = &point - &record.model_center;
            let change = step.dot(&(gradient + 0.5 * hessian.dot(&step)));
            assert!(
                (value - values.iter().copied().fold(f64::INFINITY, f64::min) - change).abs()
                    < 1e-10
            );
        }
    }
    Ok(())
}

/// Rosenbrock, Beale and helical valley reach the Moré-Garbow-Hillstrom minima.
#[test]
fn published_minima() -> Result<()> {
    for number in [1, 5, 7] {
        let case = more_garbow_hillstrom(number)?;
        let mut objective = |x: ArrayView1<'_, f64>| case.problem.objective(x);
        let mut problem = PointProblem::new(
            &mut objective,
            PointBounds::unbounded(case.design.len())?,
            case.problem.initial_design.view(),
        );
        let options = NewuoaOptions::default();
        let result = newuoa(&mut problem, &options, None)?;
        assert!(result.success, "{number}: {:?}", result.message);
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|v| v.abs() < 1e-5),
            "{number}: {:?}",
            result.point
        );
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-10);
        let last = result.history.last().unwrap();
        assert_eq!(last.radius, options.final_radius);
        assert!(last.model_hessian.is_none());
        assert_eq!((result.counts.gradient, result.counts.hessian), (0, 0));
    }
    Ok(())
}

/// A denied row keeps the best admitted sample, even during initialization.
#[test]
fn partial_initialization_and_denied_trial() -> Result<()> {
    for budget in [0, 2, 5, 8] {
        let mut observations = Vec::new();
        let mut objective = |x: ArrayView1<'_, f64>| {
            observations.push(-x[0]);
            Ok(-x[0])
        };
        let mut problem = PointProblem::new(
            &mut objective,
            PointBounds::unbounded(2)?,
            array![0., 0.].view(),
        );
        problem.evaluation_budget = EvaluationBudget {
            total: Some(budget),
        };
        let options = NewuoaOptions {
            max_evaluations: 5,
            ..Default::default()
        };
        let result = newuoa(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.n_iterations, 0);
        assert_eq!(result.counts.objective, budget.min(5));
        assert_eq!(result.counts.objective_batches, observations.len());
        assert_eq!(result.counts.subproblems, usize::from(budget >= 5));
        assert_eq!(result.feasible, (budget > 0).then_some(true));
        assert_eq!(
            result.objective_value,
            observations.into_iter().reduce(f64::min)
        );
    }
    Ok(())
}

/// Each model size supports progress callbacks even with no retained history.
#[test]
fn progress_precedes_convergence() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2) + 3. * (x[1] - 1.).powi(2));
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::unbounded(2)?,
        array![0., 0.].view(),
    );
    for count in [4, 6] {
        let options = NewuoaOptions {
            n_interpolation_points: Some(count),
            retain_history: false,
            retain_model: true,
            ..Default::default()
        };
        let mut seen = 0;
        let mut stop = |row: &NewuoaIteration| {
            assert_eq!(row.interpolation_points.as_ref().unwrap().nrows(), count);
            assert!(row.trust_radius >= row.radius && row.radius >= options.final_radius);
            seen += 1;
            row.step_kind == "converged"
        };
        let result = newuoa(&mut problem, &options, Some(&mut stop))?;
        assert_eq!(result.status, OptimizationStatus::Stopped);
        assert!(!result.success && result.history.is_empty());
        assert_eq!(result.n_iterations, seen);
        assert!(result.objective_value.unwrap() < 1e-10);
    }
    Ok(())
}

/// Invalid controls and a finite bound fail before any callback.
#[test]
fn invalid_options_and_domain() -> Result<()> {
    let mut unexpected = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected callback") };
    let mut problem = PointProblem::new(
        &mut unexpected,
        PointBounds::unbounded(2)?,
        array![0., 0.].view(),
    );
    for options in [
        NewuoaOptions {
            n_interpolation_points: Some(3),
            ..Default::default()
        },
        NewuoaOptions {
            n_interpolation_points: Some(7),
            ..Default::default()
        },
        NewuoaOptions {
            final_radius: 2.,
            ..Default::default()
        },
        NewuoaOptions {
            max_evaluations: 0,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            newuoa(&mut problem, &options, None),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    problem.bounds = PointBounds::new(
        array![0., f64::NEG_INFINITY],
        array![f64::INFINITY, f64::INFINITY],
    )?;
    assert!(matches!(
        newuoa(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    Ok(())
}

/// A step below coordinate precision cannot establish convergence.
#[test]
fn rounded_initial_step() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::unbounded(1)?,
        array![1e30].view(),
    );
    let result = newuoa(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert_eq!(result.counts.objective, 1);
    assert!(!result.success);
    Ok(())
}
