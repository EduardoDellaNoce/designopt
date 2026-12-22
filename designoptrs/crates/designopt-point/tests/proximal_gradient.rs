//! Composite stationarity, restart decisions and work for proximal gradient.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::composite::{CompositeProblem, prox_box, prox_l1, prox_nonnegative};
use designopt_point::proximal_gradient::{
    ProximalGradientAcceleration, ProximalGradientOptions, ProximalGradientRestart,
    proximal_gradient,
};
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, ArrayView2, array};
use serde_json::Value;

fn check_scalar(actual: Option<f64>, expected: &Value) {
    if expected["state"] == "unavailable" || expected["value"] == "nan" {
        assert_eq!(actual, None);
    } else if expected["value"] == "positive_infinity" {
        assert_eq!(actual, Some(f64::INFINITY));
    } else {
        assert!((actual.unwrap() - expected.as_f64().unwrap()).abs() <= 2e-15);
    }
}

fn check_vector(actual: &Array1<f64>, expected: &Value) {
    let components = expected.as_array().unwrap();
    assert_eq!(actual.len(), components.len());
    for (&x, value) in actual.iter().zip(components) {
        check_scalar(Some(x), value);
    }
}

/// Backtracking, both restart tests and budget stops preserve the accepted observation.
#[test]
fn proximal_gradient_matches_designoptpy() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G083-proximal-gradient.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let options = serde_json::from_value::<ProximalGradientOptions>(case["options"].clone());
        if case["error"] == "ValueError" {
            let name = case["options"].as_object().unwrap().keys().next().unwrap();
            match name.as_str() {
                "restart" => assert_eq!(
                    ProximalGradientRestart::from_name(case["options"][name].as_str().unwrap()),
                    None
                ),
                "acceleration" => assert_eq!(
                    ProximalGradientAcceleration::from_name(
                        case["options"][name].as_str().unwrap()
                    ),
                    None
                ),
                _ => assert!(
                    options
                        .unwrap()
                        .validate()
                        .unwrap_err()
                        .to_string()
                        .contains(name)
                ),
            }
            continue;
        }
        let mut smooth = |x: ArrayView1<'_, f64>| Ok(0.5 * (x[0] - 2.).powi(2));
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(&x - 2.);
        let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1., None);
        let mut term = |x: ArrayView1<'_, f64>| Ok(x[0].abs());
        let mut problem = CompositeProblem::new(
            &mut smooth,
            &mut gradient,
            &mut prox,
            &mut term,
            array![0.],
            None,
            Default::default(),
        )?;
        let result = proximal_gradient(&mut problem, &options.unwrap(), None)?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["message"], result.message);
        assert_eq!(case["success"], result.success);
        assert_eq!(case["feasible"].as_bool(), result.feasible);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(
            case["counts"]["objective_batches"],
            result.counts.objective_batches
        );
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        check_vector(&result.point, &case["point"]);
        check_scalar(
            result.initial_objective_value,
            &case["initial_objective_value"],
        );
        check_scalar(result.objective_value, &case["objective_value"]);
        check_scalar(result.mapping_norm, &case["mapping_norm"]);
        assert_eq!(result.mapping_threshold, case["mapping_threshold"].as_f64());
        let history = case["history"].as_array().unwrap();
        assert_eq!(history.len(), result.history.len());
        for (record, expected) in result.history.iter().zip(history) {
            assert_eq!(expected["iteration"], record.iteration);
            assert_eq!(expected["lipschitz"], record.lipschitz);
            assert_eq!(expected["backtracks"], record.backtracks);
            assert_eq!(expected["restarted"], record.restarted);
            check_vector(&record.model_point, &expected["model_point"]);
            check_vector(&record.point, &expected["point"]);
            check_vector(&record.gradient, &expected["gradient"]);
            check_scalar(Some(record.mapping_norm), &expected["mapping_norm"]);
        }
    }
    Ok(())
}

/// FISTA reaches a known objective gap sooner than ISTA on an orthogonal lasso.
#[test]
fn acceleration_closes_the_lasso_gap_sooner() -> Result<()> {
    let diagonal = array![4., 1., 2.];
    let target = array![4., -3., 0.4];
    let mut smooth = |x: ArrayView1<'_, f64>| {
        let r = &diagonal * &x - &target;
        Ok(0.5 * r.dot(&r))
    };
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(&diagonal * (&diagonal * &x - &target));
    let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1., None);
    let mut term = |x: ArrayView1<'_, f64>| Ok(x.mapv(f64::abs).sum());
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        Array1::zeros(3),
        None,
        Default::default(),
    )?;
    let ista = proximal_gradient(
        &mut problem,
        &ProximalGradientOptions {
            acceleration: ProximalGradientAcceleration::None,
            ..Default::default()
        },
        None,
    )?;
    let fista = proximal_gradient(&mut problem, &Default::default(), None)?;
    // Soft threshold each column's inner product with the target, then divide by its squared length.
    let optimum = array![15. / 16., -2., 0.];
    let minimum = 0.96875 + 2.5 + 0.08;
    let [slow, fast] = [&ista, &fista].map(|result| {
        assert!(result.success);
        assert!((&result.point - &optimum).iter().all(|x| x.abs() <= 2e-5));
        assert!((result.objective_value.unwrap() - minimum).abs() <= 1e-9);
        assert_eq!(result.history[0].lipschitz, 16.);
        assert_eq!(result.history[0].backtracks, 4);
        assert!((result.mapping_threshold.unwrap() - 1e-6 * 15_f64.hypot(2.)).abs() < 1e-18);
        assert!((result.mapping_norm.unwrap() - (result.point[1] + 2.).abs()).abs() < 1e-14);
        result
            .history
            .iter()
            .position(|row| row.objective_value - minimum <= 1e-5)
            .unwrap()
    });
    assert!(fast < slow);
    problem.evaluation_budget = EvaluationBudget { total: Some(3) };
    let capped = proximal_gradient(
        &mut problem,
        &ProximalGradientOptions {
            max_evaluations: Some(4),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(capped.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(capped.feasible, Some(true));
    assert_eq!(capped.point, capped.initial_point);
    assert_eq!(capped.counts.objective, 3);
    assert_eq!(capped.n_iterations, 0);
    assert_eq!(capped.mapping_norm, Some(15_f64.hypot(2.)));
    Ok(())
}

/// Extrapolation beyond the box resets momentum before any callback sees the design.
#[test]
fn box_restarts_protect_callbacks_and_preserve_counts() -> Result<()> {
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let (mut values, mut gradients, mut proxs, mut terms) = (0, 0, 0, 0);
    let mut smooth = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        values += 1;
        Ok(0.5 * (x[0] - 1.05).powi(2))
    };
    let mut gradient = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        gradients += 1;
        Ok(&x - 1.05)
    };
    let mut prox = |v: ArrayView2<'_, f64>, step| {
        proxs += v.nrows();
        prox_box(v, step, &bounds)
    };
    let mut term = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        terms += 1;
        Ok(0.)
    };
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        array![0.],
        Some(bounds.clone()),
        Default::default(),
    )?;
    let options = ProximalGradientOptions {
        initial_lipschitz: 2.,
        restart: ProximalGradientRestart::None,
        max_iterations: 4,
        ..Default::default()
    };
    let result = proximal_gradient(&mut problem, &options, None)?;
    assert!(result.success);
    assert_eq!(result.point, array![1.]);
    assert_eq!(result.mapping_norm, Some(0.));
    let before = &result.history[result.n_iterations - 2];
    assert!(before.restarted);
    assert_eq!(before.mapping_norm, 2. * (1. - before.point[0]));
    assert_eq!(values, terms);
    assert_eq!(result.counts.objective, values);
    assert_eq!(result.counts.gradient, gradients);
    assert_eq!(result.counts.subproblems, proxs);
    Ok(())
}

/// A stop at an exact minimum precedes convergence even with sparse history.
#[test]
fn callback_sees_every_step_and_can_stop_at_the_minimum() -> Result<()> {
    let mut smooth = |_: ArrayView1<'_, f64>| Ok(0.);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0.]);
    let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1., None);
    let mut term = |x: ArrayView1<'_, f64>| Ok(x[0].abs());
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        array![4.],
        None,
        Default::default(),
    )?;
    let options = ProximalGradientOptions {
        acceleration: ProximalGradientAcceleration::None,
        history_stride: 3,
        history_limit: Some(2),
        ..Default::default()
    };
    let mut seen = Vec::new();
    let result = proximal_gradient(
        &mut problem,
        &options,
        Some(&mut |record| {
            seen.push(record.iteration);
            assert_eq!(record.counts.objective, record.iteration + 1);
            record.point[0] == 0.
        }),
    )?;
    assert_eq!(seen, [1, 2, 3, 4]);
    assert_eq!(
        result
            .history
            .iter()
            .map(|r| r.iteration)
            .collect::<Vec<_>>(),
        [3, 4]
    );
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success);
    assert_eq!(result.mapping_norm, Some(0.));
    Ok(())
}

/// A gradient step lost to rounding at an accepted point cannot certify stationarity.
#[test]
fn unavailable_mapping_keeps_the_accepted_point() -> Result<()> {
    let mut smooth =
        |x: ArrayView1<'_, f64>| Ok(0.5 * (x[0] - 1e16).powi(2) + 0.25 * (x[0] - 1e16));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(&x - 1e16 + 0.25);
    let mut prox = |v: ArrayView2<'_, f64>, _| Ok(v.to_owned());
    let mut term = |_: ArrayView1<'_, f64>| Ok(0.);
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        array![0.],
        None,
        Default::default(),
    )?;
    let result = proximal_gradient(&mut problem, &Default::default(), None)?;
    assert_eq!(result.point, array![1e16]);
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success);
    assert_eq!(result.mapping_norm, Some(f64::INFINITY));
    assert_eq!(result.history.last().unwrap().mapping_norm, f64::INFINITY);
    Ok(())
}

/// Shrinkage can round away only after backtracking has reduced the proximal step.
#[test]
fn lost_shrinkage_stops_backtracking_without_acceptance() -> Result<()> {
    let mut smooth = |x: ArrayView1<'_, f64>| Ok(2. * (x[0] - 1.).powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(4. * (&x - 1.));
    let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1e-16, None);
    let mut term = |x: ArrayView1<'_, f64>| Ok(1e-16 * x[0].abs());
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        array![1.],
        None,
        Default::default(),
    )?;
    let result = proximal_gradient(
        &mut problem,
        &ProximalGradientOptions {
            mapping_tolerance: 0.,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.point, array![1.]);
    Ok(())
}

/// The start can lie outside the convex domain. A proximal trial cannot.
#[test]
fn only_initial_and_model_designs_may_be_excluded() -> Result<()> {
    let mut smooth = |_: ArrayView1<'_, f64>| Ok(0.);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0.]);
    let mut prox = prox_nonnegative;
    let mut term = |x: ArrayView1<'_, f64>| Ok(if x[0] >= 0. { 0. } else { f64::INFINITY });
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        array![-1.],
        None,
        Default::default(),
    )?;
    let result = proximal_gradient(
        &mut problem,
        &ProximalGradientOptions {
            max_evaluations: Some(1),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.objective_value, Some(f64::INFINITY));
    assert_eq!(result.feasible, Some(false));
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    let result = proximal_gradient(&mut problem, &Default::default(), None)?;
    assert!(result.success);
    assert_eq!(result.point, array![0.]);

    let mut invalid = |v: ArrayView2<'_, f64>, _| Ok(&v * 0.5);
    problem.prox = &mut invalid;
    let error = proximal_gradient(&mut problem, &Default::default(), None).unwrap_err();
    assert!(error.to_string().contains("domain of nonsmooth_value"));
    Ok(())
}
