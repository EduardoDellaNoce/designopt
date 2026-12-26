//! Check BOBYQA curvature, local resolution and objective row accounting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::bobyqa::{BobyqaIteration, BobyqaOptions, bobyqa};
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-10,
        "{actual} differs from {expected}"
    );
}

/// A step along a bound and the next geometry correction match DesignOptPy.
#[test]
fn bounded_steps_match_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G118-bobyqa.json")).unwrap();
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2) + (x[0] + x[1] - 2.).powi(2));
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![-2., -2.], array![1.4, 2.])?,
        array![0., 0.].view(),
    );
    let options = BobyqaOptions {
        n_interpolation_points: Some(
            data["options"]["n_interpolation_points"].as_u64().unwrap() as usize
        ),
        max_iterations: data["options"]["max_iterations"].as_u64().unwrap() as usize,
        retain_model: data["options"]["retain_model"].as_bool().unwrap(),
        ..Default::default()
    };
    let result = bobyqa(&mut problem, &options, None)?;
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
        assert_eq!(expected["rescue_evaluations"], record.rescue_evaluations);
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
        let gradient = record.model_gradient.as_ref().unwrap();
        let hessian = record.model_hessian.as_ref().unwrap();
        for i in 0..2 {
            close(gradient[i], &expected["model_gradient"][i]);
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
        assert_eq!(points.dim(), (6, 2));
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
            PointBounds::new(
                Array1::from_elem(case.design.len(), -10.0),
                Array1::from_elem(case.design.len(), 10.0),
            )?,
            case.problem.initial_design.view(),
        );
        let options = BobyqaOptions::default();
        let result = bobyqa(&mut problem, &options, None)?;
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
            PointBounds::new(array![-3., -3.], array![3., 3.])?,
            array![0., 0.].view(),
        );
        problem.evaluation_budget = EvaluationBudget {
            total: Some(budget),
        };
        let options = BobyqaOptions {
            max_evaluations: 5,
            ..Default::default()
        };
        let result = bobyqa(&mut problem, &options, None)?;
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

/// After two initial rows round to the same point, RESCUE needs only one new observation.
#[test]
fn rescue_of_coincident_samples() -> Result<()> {
    // At 2^52 the spacing between successive larger numbers is one.
    // The initial offsets 0.625 and 1.25 both round to one. Centering at
    // this better sample allows RESCUE to take a step in each direction.
    let origin = 2.0_f64.powi(52);
    for budget in [3, 10] {
        let mut seen = Vec::new();
        let mut cost = |x: ArrayView1<'_, f64>| {
            seen.push(x[0] - origin);
            Ok((x[0] - origin - 1.0).powi(2))
        };
        let mut problem = PointProblem::new(
            &mut cost,
            PointBounds::new(array![origin], array![origin + 4.0])?,
            array![origin].view(),
        );
        let options = BobyqaOptions {
            initial_radius: 0.625,
            final_radius: 0.625,
            max_evaluations: budget,
            retain_model: true,
            ..Default::default()
        };
        let result = bobyqa(&mut problem, &options, None)?;
        assert_eq!(result.point, array![origin + 1.0]);
        assert_eq!(result.feasible, Some(true));
        assert_eq!(result.counts.objective, seen.len());
        if budget == 3 {
            assert_eq!(seen, [0.0, 1.0, 1.0]);
            assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
            assert!(!result.success && result.history.is_empty());
        } else {
            assert!(result.success, "{}", result.message);
            assert_eq!(seen, [0.0, 1.0, 1.0, 2.0]);
            let rebuilt = &result.history[0];
            assert_eq!(rebuilt.step_kind, "rescue");
            assert_eq!(rebuilt.rescue_evaluations, 1);
            assert_eq!(rebuilt.counts.objective, 4);
            let points = rebuilt.interpolation_points.as_ref().unwrap();
            assert!(points.rows().into_iter().any(|row| row[0] == origin + 2.0));
        }
    }
    Ok(())
}

/// Every observed row respects the box. A fixed coordinate has no model derivatives.
#[test]
fn bounded_trials_and_models() -> Result<()> {
    for count in [4, 5, 6] {
        let mut evaluations = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            assert!((-1.0..=1.0).contains(&x[0]) && (-2.0..=2.0).contains(&x[2]));
            assert_eq!(x[1], 7.0);
            evaluations += 1;
            Ok((x[0] - 2.0).powi(2) + 3.0 * (x[2] + 0.25).powi(2))
        };
        let mut problem = PointProblem::new(
            &mut objective,
            PointBounds::new(array![-1., 7., -2.], array![1., 7., 2.])?,
            array![-0.95, 7., 2.].view(),
        );
        let options = BobyqaOptions {
            n_interpolation_points: Some(count),
            retain_model: true,
            retain_history: false,
            ..Default::default()
        };
        let mut seen = 0;
        let mut stop = |row: &BobyqaIteration| {
            assert_eq!(row.interpolation_points.as_ref().unwrap().dim(), (count, 3));
            assert_eq!(row.model_gradient.as_ref().unwrap()[1], 0.0);
            assert!(
                row.model_hessian
                    .as_ref()
                    .unwrap()
                    .row(1)
                    .iter()
                    .all(|&v| v == 0.0)
            );
            assert!(row.trust_radius >= row.radius && row.radius >= options.final_radius);
            if let Some(trial) = &row.trial_point {
                let step = trial - &row.model_center;
                assert!(step.dot(&step).sqrt() <= row.trust_radius + 1e-14);
            }
            seen += 1;
            row.step_kind == "converged"
        };
        let result = bobyqa(&mut problem, &options, Some(&mut stop))?;
        assert_eq!(
            result.status,
            OptimizationStatus::Stopped,
            "{}",
            result.message
        );
        assert!(!result.success && result.history.is_empty());
        assert_eq!(result.counts.objective, evaluations);
        assert_eq!(result.n_iterations, seen);
        assert!((result.point[0] - 1.0).abs() < 2e-6 && (result.point[2] + 0.25).abs() < 2e-6);
    }
    Ok(())
}

/// A singleton box needs one row. A zero iteration limit on a free box keeps only its start.
#[test]
fn fixed_and_unsearched_domains() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::new(array![0.], array![0.])?,
        array![0.].view(),
    );
    let fixed = bobyqa(&mut problem, &Default::default(), None)?;
    assert!(fixed.success);
    assert_eq!(fixed.counts.objective, 1);
    assert_eq!(fixed.n_iterations, 0);
    problem.bounds = PointBounds::new(array![-2.], array![2.])?;
    let options = BobyqaOptions {
        max_iterations: 0,
        ..Default::default()
    };
    let stopped = bobyqa(&mut problem, &options, None)?;
    assert_eq!(stopped.status, OptimizationStatus::MaxIterations);
    assert!(!stopped.success);
    assert_eq!(stopped.counts.objective, 1);
    Ok(())
}

/// Invalid controls and unsupported boxes fail before any callback.
#[test]
fn invalid_options_and_domain() -> Result<()> {
    let mut unexpected = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected callback") };
    let mut problem = PointProblem::new(
        &mut unexpected,
        PointBounds::new(array![-1., -1.], array![1., 1.])?,
        array![0., 0.].view(),
    );
    for options in [
        BobyqaOptions {
            n_interpolation_points: Some(3),
            ..Default::default()
        },
        BobyqaOptions {
            n_interpolation_points: Some(7),
            ..Default::default()
        },
        BobyqaOptions {
            final_radius: 2.,
            ..Default::default()
        },
        BobyqaOptions {
            max_evaluations: 0,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            bobyqa(&mut problem, &options, None),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    for bounds in [
        PointBounds::unbounded(2)?,
        PointBounds::new(array![0., 0.], array![1., 2.])?,
    ] {
        problem.bounds = bounds;
        assert!(matches!(
            bobyqa(&mut problem, &Default::default(), None),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    problem.bounds = PointBounds::new(array![0., 0.], array![0., 0.])?;
    let explicit = BobyqaOptions {
        n_interpolation_points: Some(3),
        ..Default::default()
    };
    assert!(matches!(
        bobyqa(&mut problem, &explicit, None),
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
        PointBounds::new(array![0.], array![2e30])?,
        array![1e30].view(),
    );
    let result = bobyqa(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert_eq!(result.counts.objective, 1);
    assert!(!result.success);
    Ok(())
}
