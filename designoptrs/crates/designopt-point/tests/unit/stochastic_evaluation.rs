//! Sample rows, shared row limits and full-gradient stationarity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{BatchError, StochasticEvaluator, StochasticProblem};
use crate::{EvaluationBudget, EvaluationCounts, OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView2, array};
use serde_json::{Value, json};

/// A rounded mean at the cutoff must preserve the verdict of the exact sample rows.
#[test]
fn full_gradient_matches_reference() {
    let vectors: Value = serde_json::from_str(include_str!(
        "../data/reference-vectors/G078-stochastic-evaluation.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let slopes: Vec<f64> = serde_json::from_value(case["slopes"].clone()).unwrap();
        let intercept = case["intercept"].as_f64().unwrap();
        let point =
            Array1::from_vec(serde_json::from_value(case["initial_design"].clone()).unwrap());
        let n = case["n_samples"].as_u64().unwrap() as usize;
        let mut loss = |x: ArrayView2<'_, f64>, ids: &[usize]| {
            Ok(Array1::from_shape_fn(ids.len(), |j| {
                intercept + slopes[ids[j]] * x[[j, 0]]
            }))
        };
        let mut gradient = |x: ArrayView2<'_, f64>, ids: &[usize]| {
            Ok(Array2::from_shape_fn(x.dim(), |(j, _)| slopes[ids[j]]))
        };
        let problem = StochasticProblem::new(
            &mut loss,
            &mut gradient,
            n,
            point.clone(),
            None,
            EvaluationBudget::default(),
        );
        if let Some(field) = case["error"].as_str() {
            assert!(problem.err().unwrap().to_string().contains(field));
            continue;
        }
        let mut problem = problem.unwrap();
        let cap = case["max_evaluations"].as_u64().unwrap() as usize;
        let mut evaluator = StochasticEvaluator::new(&mut problem, Some(cap));
        assert_eq!(case["max_iterations"], 0);
        let scale = evaluator.initial_stationarity_scale().unwrap();
        let value = evaluator.objective(&point, None).unwrap();
        assert_eq!(case["objective_value"], value);
        let tolerance = case["gradient_tolerance"].as_f64().unwrap();
        let (status, norm) = match evaluator.qualify(&point, scale, tolerance) {
            Ok((status, f64::INFINITY)) => (
                status,
                json!({"state": "nonfinite", "value": "positive_infinity"}),
            ),
            Ok((status, norm)) => (status, json!(norm)),
            Err(BatchError::Denied(message)) => {
                assert_eq!(message, "evaluation_budget exceeded for gradient.");
                (
                    OptimizationStatus::MaxEvaluations,
                    json!({"state": "unavailable"}),
                )
            }
            Err(BatchError::Invalid(error)) => panic!("{error}"),
        };
        assert_eq!(case["status"], status.as_str(), "{case}");
        assert_eq!(case["projected_gradient_norm"], norm, "{case}");
        let counts = evaluator.counts();
        assert_eq!(case["counts"]["objective"], counts.objective);
        assert_eq!(
            case["counts"]["objective_batches"],
            counts.objective_batches
        );
        assert_eq!(case["counts"]["gradient"], counts.gradient);
    }
}

/// Both callbacks receive the supplied order, including repeated samples.
#[test]
fn repeated_indices_contribute_to_both_means() {
    let targets = array![[1., 1.], [0., -1.], [3., 4.]];
    let point = array![1., 1.];
    let indices = [2, 0, 2];
    let mut loss = |x: ArrayView2<'_, f64>, ids: &[usize]| {
        let differences = &x - &targets.select(ndarray::Axis(0), ids);
        Ok(differences.mapv(|v| 0.5 * v * v).sum_axis(ndarray::Axis(1)))
    };
    let mut gradient = |x: ArrayView2<'_, f64>, ids: &[usize]| {
        assert_eq!(x, Array2::<f64>::ones((3, 2)));
        assert_eq!(ids, indices);
        Ok(&x - &targets.select(ndarray::Axis(0), ids))
    };
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        3,
        point.clone(),
        None,
        EvaluationBudget::default(),
    )
    .unwrap();
    let mut evaluator = StochasticEvaluator::new(&mut problem, None);
    assert_eq!(
        evaluator.gradient(&point, Some(&indices)).unwrap(),
        array![-4. / 3., -2.]
    );
    assert_eq!(
        evaluator.objective(&point, Some(&indices)).unwrap(),
        13. / 3.
    );
    assert_eq!(evaluator.objective(&point, None).unwrap(), 3.);
    assert_eq!(
        evaluator.counts(),
        EvaluationCounts {
            objective: 6,
            objective_batches: 2,
            gradient: 3,
            ..Default::default()
        }
    );
}

/// Projecting each sample separately would give the wrong gradient at the lower bound.
#[test]
fn projection_follows_averaging() {
    let mut loss = |_: ArrayView2<'_, f64>, _: &[usize]| unreachable!();
    let mut gradient = |x: ArrayView2<'_, f64>, ids: &[usize]| {
        assert_eq!(ids, [0, 1]);
        Ok(Array2::from_shape_fn(x.dim(), |(j, k)| {
            x[[j, k]] - [-12., 4.][ids[j]]
        }))
    };
    let bounds = PointBounds::new(array![0.], array![10.]).unwrap();
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        2,
        array![10.],
        Some(bounds),
        EvaluationBudget::default(),
    )
    .unwrap();
    let mut evaluator = StochasticEvaluator::new(&mut problem, None);
    let scale = evaluator.initial_stationarity_scale().unwrap();
    assert_eq!(scale, 14.);
    for (x, expected, norm) in [
        (0., OptimizationStatus::Converged, 0.),
        (3., OptimizationStatus::Converged, 7.),
        (4., OptimizationStatus::Stalled, 8.),
    ] {
        assert_eq!(
            evaluator.qualify(&array![x], scale, 0.5).unwrap(),
            (expected, norm)
        );
    }
    assert_eq!(evaluator.counts().gradient, 8);
}

/// A denied full gradient leaves all remaining rows available to a smaller batch.
#[test]
fn tighter_limit_denies_the_entire_batch_before_calling() {
    for (total, cap) in [(5, 6), (6, 5)] {
        let mut calls = Vec::new();
        let mut loss = |x: ArrayView2<'_, f64>, _: &[usize]| Ok(x.column(0).to_owned());
        let mut gradient = |x: ArrayView2<'_, f64>, ids: &[usize]| {
            calls.push(ids.to_vec());
            Ok(x.to_owned())
        };
        let point = array![0.];
        let mut problem = StochasticProblem::new(
            &mut loss,
            &mut gradient,
            2,
            point.clone(),
            None,
            EvaluationBudget { total: Some(total) },
        )
        .unwrap();
        let mut evaluator = StochasticEvaluator::new(&mut problem, Some(cap));
        let scale = evaluator.initial_stationarity_scale().unwrap();
        assert_eq!(scale, 1.);
        assert_eq!(evaluator.objective(&point, None).unwrap(), 0.);
        assert!(matches!(
            evaluator.qualify(&point, scale, 1e-6),
            Err(BatchError::Denied(_))
        ));
        assert_eq!(evaluator.gradient(&point, Some(&[1])).unwrap(), point);
        assert_eq!(evaluator.counts().gradient, 3);
        assert_eq!(calls, [vec![0, 1], vec![1]]);
    }
}

/// Validate the problem before allocating samples or calling either callback.
#[test]
fn invalid_sample_count_and_design_are_rejected() {
    let bounds = PointBounds::new(array![0.], array![1.]).unwrap();
    for (n, initial, field) in [
        (usize::MAX, array![0.], "n_samples"),
        (1, array![], "initial_design"),
        (1, array![f64::INFINITY], "initial_design"),
        (1, array![0., 0.], "bounds"),
        (1, array![2.], "bounds"),
    ] {
        let error = StochasticProblem::new(
            &mut |_, _| unreachable!(),
            &mut |_, _| unreachable!(),
            n,
            initial,
            Some(bounds.clone()),
            EvaluationBudget::default(),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains(field));
    }
}

/// Only invoked callbacks cost rows, even when they return malformed data.
#[test]
fn invalid_samples_and_rows_are_rejected_before_averaging() {
    let point = array![0.];
    let mut loss = |_: ArrayView2<'_, f64>, _: &[usize]| Ok(array![0.]);
    let mut gradient = |_: ArrayView2<'_, f64>, _: &[usize]| Ok(array![[f64::INFINITY]]);
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        2,
        point.clone(),
        None,
        EvaluationBudget::default(),
    )
    .unwrap();
    let mut evaluator = StochasticEvaluator::new(&mut problem, None);
    for ids in [&[][..], &[2]] {
        assert!(matches!(
            evaluator.gradient(&point, Some(ids)),
            Err(BatchError::Invalid(error)) if error.to_string().contains("sample_indices")
        ));
    }
    assert!(matches!(
        evaluator.objective(&point, None),
        Err(BatchError::Invalid(error)) if error.to_string().contains("objective")
    ));
    for ids in [None, Some(&[0][..])] {
        assert!(matches!(
            evaluator.gradient(&point, ids),
            Err(BatchError::Invalid(error)) if error.to_string().contains("gradient")
        ));
    }
    assert_eq!(evaluator.counts().objective, 2);
    assert_eq!(evaluator.counts().gradient, 3);
}
