//! Projected mini-batch updates, sample accounting and full-gradient evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::stochastic::StochasticProblem;
use designopt_point::stochastic_gradient::{
    LearningRateSchedule, StochasticGradientIteration, StochasticGradientOptions,
    StochasticGradientProgressCallback, StochasticGradientResult, StochasticGradientUpdate,
    stochastic_gradient,
};
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

fn quadratic(
    n: usize,
    bounds: Option<PointBounds>,
    options: &StochasticGradientOptions,
    progress: Option<&mut StochasticGradientProgressCallback<'_>>,
) -> Result<StochasticGradientResult> {
    let mut loss =
        |x: ArrayView2<'_, f64>, _: &[usize]| Ok(x.column(0).mapv(|v| 0.5 * (v - 2.).powi(2)));
    let mut gradient = |x: ArrayView2<'_, f64>, _: &[usize]| Ok(&x - 2.);
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        n,
        array![0.],
        bounds,
        EvaluationBudget::default(),
    )?;
    stochastic_gradient(
        &mut problem,
        &mut ChaCha8Rng::seed_from_u64(7),
        options,
        progress,
    )
}

/// All update rules match the single-sample reference, including missing evidence after a denial.
#[test]
fn stochastic_gradient_matches_reference() {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G084-stochastic-gradient.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let options: StochasticGradientOptions =
            serde_json::from_value(case["options"].clone()).unwrap();
        let outcome = quadratic(1, None, &options, None);
        if let Some(field) = case["error"].as_str() {
            assert!(outcome.unwrap_err().to_string().contains(field));
            continue;
        }
        let result = outcome.unwrap();
        for (field, actual) in [
            ("point", Some(result.point[0])),
            ("initial_objective_value", result.initial_objective_value),
            ("objective_value", result.objective_value),
            ("projected_gradient_norm", result.projected_gradient_norm),
        ] {
            if let Some(expected) = case[field].as_f64() {
                let value = actual.unwrap();
                assert!(
                    (value - expected).abs() <= 2e-15 * expected.abs(),
                    "{field} = {value} for {case}"
                );
            } else {
                let missing = if field == "projected_gradient_norm" {
                    json!({"state": "unavailable"})
                } else {
                    json!({"state": "nonfinite", "value": "nan"})
                };
                assert_eq!(case[field], missing);
                assert_eq!(actual, None);
            }
        }
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["n_iterations"], result.n_iterations);
        assert_eq!(
            case["feasible"],
            result
                .feasible
                .map_or(json!({"state":"unavailable"}), |value| json!(value))
        );
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(
            case["counts"]["objective_batches"],
            result.counts.objective_batches
        );
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
    }
}

/// A denied final gradient cannot certify an exact least-squares solution.
#[test]
fn regression_requires_fresh_full_gradient() -> Result<()> {
    let features = [1., 2., -1.];
    let targets = [3., 4., -1.];
    let mut loss = |x: ArrayView2<'_, f64>, ids: &[usize]| {
        Ok(Array1::from_shape_fn(ids.len(), |j| {
            let i = ids[j];
            0.5 * (x[[j, 0]] * features[i] - targets[i]).powi(2)
        }))
    };
    let mut gradient = |x: ArrayView2<'_, f64>, ids: &[usize]| {
        Ok(Array2::from_shape_fn(x.dim(), |(j, k)| {
            let i = ids[j];
            (x[[j, k]] * features[i] - targets[i]) * features[i]
        }))
    };
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        3,
        array![0.],
        None,
        EvaluationBudget { total: Some(15) },
    )?;
    for (cap, status, rows) in [
        (None, OptimizationStatus::Converged, 9),
        (Some(14), OptimizationStatus::MaxEvaluations, 6),
    ] {
        let options = StochasticGradientOptions {
            max_iterations: 1,
            learning_rate: 0.5,
            max_evaluations: cap,
            ..Default::default()
        };
        let result = stochastic_gradient(
            &mut problem,
            &mut ChaCha8Rng::seed_from_u64(3),
            &options,
            None,
        )?;
        assert_eq!(result.point, array![2.]);
        assert_eq!(result.objective_value, Some(1. / 3.));
        assert_eq!(result.status, status);
        assert_eq!(result.success, status == OptimizationStatus::Converged);
        assert_eq!(result.projected_gradient_norm, result.success.then_some(0.));
        assert_eq!((result.counts.objective, result.counts.gradient), (6, rows));
    }
    Ok(())
}

/// A seeded shuffle visits every row once and weights the last short batch by its size.
#[test]
fn seeded_short_batches_repeat_and_weight_loss() -> Result<()> {
    let mut calls = Vec::new();
    let mut loss = |x: ArrayView2<'_, f64>, ids: &[usize]| {
        Ok(Array1::from_shape_fn(ids.len(), |j| {
            0.5 * (x[[j, 0]] - ids[j] as f64).powi(2)
        }))
    };
    let mut gradient = |x: ArrayView2<'_, f64>, ids: &[usize]| {
        calls.push(ids.to_vec());
        Ok(Array2::from_shape_fn(x.dim(), |(j, k)| {
            x[[j, k]] - ids[j] as f64
        }))
    };
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        5,
        array![0.],
        None,
        Default::default(),
    )?;
    let options = StochasticGradientOptions {
        batch_size: 3,
        learning_rate: 1.,
        max_iterations: 2,
        record_full_objective: true,
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let result = stochastic_gradient(&mut problem, &mut rng, &options, None)?;
    let mut replay = result.initial_rng_state.clone().unwrap();
    assert_eq!(replay, ChaCha8Rng::seed_from_u64(42));
    let repeated = stochastic_gradient(&mut problem, &mut replay, &options, None)?;
    assert_eq!(result.point, repeated.point);
    assert_eq!(calls.len(), 12);
    assert_eq!(calls[..6], calls[6..]);
    for batches in calls[1..5].as_chunks::<2>().0 {
        assert_eq!((batches[0].len(), batches[1].len()), (3, 2));
        let mut order = batches.concat();
        order.sort_unstable();
        assert_eq!(order, [0, 1, 2, 3, 4]);
    }
    let mean_first = calls[1].iter().sum::<usize>() as f64 / 3.;
    let mean_last = calls[2].iter().sum::<usize>() as f64 / 2.;
    let first = calls[1].iter().map(|&i| 0.5 * (i as f64).powi(2));
    let last = calls[2]
        .iter()
        .map(|&i| 0.5 * (mean_first - i as f64).powi(2));
    let record = &result.history[0];
    assert!((record.mean_batch_loss - first.chain(last).sum::<f64>() / 5.).abs() < 1e-14);
    assert!((record.point[0] - mean_last).abs() < 1e-14);
    assert!((record.gradient_norm - (mean_first - mean_last).abs()).abs() < 1e-14);
    assert!(
        (record.objective_value.unwrap() - (1. + 0.5 * (mean_last - 2.).powi(2))).abs() < 1e-14
    );
    assert_eq!((result.counts.objective, result.counts.gradient), (20, 20));
    assert_eq!(result.initial_objective_value, None);
    Ok(())
}

/// The callback sees the completed update even when the optional endpoint loss is denied.
#[test]
fn denied_epoch_loss_preserves_update_and_callback_priority() -> Result<()> {
    let options = StochasticGradientOptions {
        learning_rate: 1.,
        max_evaluations: Some(3),
        record_full_objective: true,
        ..Default::default()
    };
    for (stop, status) in [
        (false, OptimizationStatus::MaxEvaluations),
        (true, OptimizationStatus::Stopped),
    ] {
        let mut seen = Vec::new();
        let mut callback = |record: &StochasticGradientIteration| {
            seen.push(record.iteration);
            stop
        };
        let result = quadratic(1, None, &options, Some(&mut callback))?;
        assert_eq!(seen, [1]);
        assert_eq!(result.status, status);
        assert!(!result.success);
        assert_eq!(result.n_iterations, 1);
        assert_eq!(result.history.len(), 1);
        assert_eq!(result.history[0].point, array![2.]);
        assert_eq!(result.point, result.history[0].point);
        assert_eq!(result.history[0].objective_value, None);
        assert_eq!(result.objective_value, None);
        assert_eq!((result.counts.objective, result.counts.gradient), (1, 2));
    }
    Ok(())
}

/// A partial epoch keeps the last step without claiming a completed epoch or a full loss.
#[test]
fn interrupted_batch_keeps_only_completed_updates() -> Result<()> {
    let options = StochasticGradientOptions {
        batch_size: 2,
        max_evaluations: Some(8),
        ..Default::default()
    };
    let result = quadratic(3, None, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!((result.counts.objective, result.counts.gradient), (3, 5));
    assert_eq!(result.point, array![0.02]);
    assert_eq!(result.n_iterations, 0);
    assert!(result.history.is_empty());
    assert_eq!(result.objective_value, None);
    Ok(())
}

/// Nesterov samples stay in the box and thinning never skips a callback.
#[test]
fn projected_lookahead_and_history_limit() -> Result<()> {
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let options = StochasticGradientOptions {
        update: StochasticGradientUpdate::Nesterov,
        learning_rate: 0.5,
        max_iterations: 3,
        schedule: LearningRateSchedule::InverseTime,
        history_limit: Some(1),
        ..Default::default()
    };
    let mut seen = Vec::new();
    let mut callback = |record: &StochasticGradientIteration| {
        seen.push(record.iteration);
        record.iteration == 3
    };
    let stopped = quadratic(1, Some(bounds.clone()), &options, Some(&mut callback))?;
    assert_eq!(seen, [1, 2, 3]);
    assert_eq!(stopped.status, OptimizationStatus::Stopped);
    assert_eq!(stopped.history.len(), 1);
    assert_eq!(stopped.history[0].learning_rate, 1. / 6.);
    assert_eq!(stopped.objective_value, None);
    let qualified = quadratic(1, Some(bounds), &options, None)?;
    assert!(qualified.success);
    assert_eq!(qualified.point, array![1.]);
    Ok(())
}

/// An overflowing coordinate must fail before clipping can hide it.
#[test]
fn projection_cannot_hide_overflow() -> Result<()> {
    let options = StochasticGradientOptions {
        learning_rate: 1e308,
        ..Default::default()
    };
    let result = quadratic(
        1,
        Some(PointBounds::new(array![0.], array![1.])?),
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success);
    assert_eq!(result.point, array![0.]);
    Ok(())
}
