//! Check rectangular dogleg geometry, stationarity and accounting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::dogbox::{DogboxIteration, DogboxOptions, dogbox};
use designopt_point::least_squares::LeastSquaresLoss;
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    let target = expected.as_f64().unwrap();
    assert!(
        (actual - target).abs() <= 1e-13 * target.abs().max(1.0),
        "{actual} != {target}"
    );
}

/// A truncated first leg still turns toward the Gauss-Newton point before x reaches its limit.
#[test]
fn rectangular_trials_match_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G093-dogbox.json")).unwrap();
    let bounds = PointBounds::new(array![-0.7, -0.85], array![2.4, 0.64])?;
    for case in data["cases"].as_array().unwrap() {
        let mut options = DogboxOptions {
            initial_radius: case["initial_radius"].as_f64().unwrap(),
            ..Default::default()
        };
        options.common.max_evaluations =
            Some(case["evaluation_budget"]["total"].as_u64().unwrap() as usize);
        let mut residual =
            |x: ArrayView1<'_, f64>| Ok(array![x[0] - 2., 2. * x[0] + 4. * x[1] - 4.]);
        let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1., 0.], [2., 4.]]);
        let run = dogbox(
            &mut residual,
            array![0., 0.].view(),
            Some(&bounds),
            &options,
            Some(&mut jacobian),
            None,
        );
        if let Some(error) = case["error"].as_str() {
            assert!(matches!(run, Err(DesignOptError::InvalidInput(message)) if message == error));
            continue;
        }
        let result = run?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(case["counts"]["gradient"], result.counts.gradient);
        assert_eq!(case["counts"]["subproblems"], result.counts.subproblems);
        close(result.objective_value.unwrap(), &case["objective_value"]);
        close(result.gradient_norm.unwrap(), &case["gradient_norm"]);
        for i in 0..2 {
            close(result.point[i], &case["point"][i]);
        }
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.n_iterations, history.len());
        assert_eq!(result.history.len(), history.len());
        for (trial, reference) in result.history.iter().zip(history) {
            assert_eq!(reference["step_accepted"], trial.step_accepted);
            assert_eq!(reference["jacobian_rank"], trial.jacobian_rank);
            for i in 0..2 {
                close(trial.trial_point[i], &reference["trial_point"][i]);
            }
            close(trial.trust_radius, &reference["trust_radius"]);
            close(trial.next_trust_radius, &reference["next_trust_radius"]);
            close(trial.predicted_reduction, &reference["predicted_reduction"]);
            close(trial.actual_reduction, &reference["actual_reduction"]);
            close(trial.agreement_ratio, &reference["agreement_ratio"]);
        }
    }
    Ok(())
}

/// The first step frees x, the second blocks y, and the fixed variable never moves.
#[test]
fn a_gradient_sign_change_releases_a_coordinate() -> Result<()> {
    let bounds = PointBounds::new(
        array![0., f64::NEG_INFINITY, 1.],
        array![f64::INFINITY, 0.7, 1.],
    )?;
    let mut residual = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        Ok(array![x[0] - x[1] + 0.5, x[1] - 0.75, x[2]])
    };
    let mut jacobian =
        |_: ArrayView1<'_, f64>| Ok(array![[1., -1., 0.], [0., 1., 0.], [0., 0., 1.]]);
    let result = dogbox(
        &mut residual,
        array![0., 0., 1.].view(),
        Some(&bounds),
        &DogboxOptions::default(),
        Some(&mut jacobian),
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.history[0].free_variables, array![false, true, false]);
    assert_eq!(result.history[1].free_variables, array![true, true, false]);
    assert!((result.history[0].point[1] - 0.625).abs() < 1e-14);
    assert!((result.point[0] - 0.2).abs() < 1e-14);
    assert_eq!(result.point[1], 0.7);
    assert!(result.gradient_norm.unwrap() < 1e-14);
    Ok(())
}

/// Rosenbrock reaches its published minimum with one Jacobian per accepted design.
#[test]
fn bounded_rosenbrock_reuses_the_model_after_rejection() -> Result<()> {
    let reference = more_garbow_hillstrom(1)?;
    let bounds = PointBounds::new(array![-2., -2.], array![2., 2.])?;
    let mut calls = 0;
    let mut residual = |x: ArrayView1<'_, f64>| {
        assert!(bounds.contains(x));
        calls += 1;
        reference.problem.residual(x)
    };
    let mut options = DogboxOptions::default();
    options.common.retain_derivative_records = true;
    options.common.evaluation_batch_size = None;
    let result = dogbox(
        &mut residual,
        reference.problem.initial_design.view(),
        Some(&bounds),
        &options,
        None,
        None,
    )?;
    assert!(result.success);
    assert!((result.objective_value.unwrap() - reference.value).abs() < 1e-14);
    assert_eq!(result.counts.objective, calls);
    assert_eq!(result.counts.subproblems, result.n_iterations);
    let mut fresh = true;
    let mut evaluations = 1; // The final stationarity check.
    for trial in &result.history {
        assert_eq!(trial.jacobian_record.is_some(), fresh);
        evaluations += usize::from(fresh);
        fresh = trial.step_accepted;
    }
    assert_eq!(result.counts.gradient, evaluations);
    Ok(())
}

/// A callback sees true Huber cost reductions even with no retained history or derivatives.
#[test]
fn huber_progress_stop_precedes_the_small_step_check() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0], x[0], x[0] - 6.]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(Array2::ones((3, 1)));
    let mut options = DogboxOptions::default();
    options.common.loss = LeastSquaresLoss::Huber;
    options.common.loss_scale = 2.;
    options.common.step_tolerance = 1.;
    options.common.retain_history = false;
    options.common.retain_derivatives = false;
    let mut stop = |trial: &DogboxIteration| {
        assert!(
            trial.jacobian.is_none()
                && trial.search_direction.is_none()
                && trial.gradient.is_none()
        );
        assert!((trial.actual_reduction - 0.96).abs() < 1e-14);
        assert!((trial.predicted_reduction - 0.8).abs() < 1e-14);
        assert_eq!(trial.counts.objective, 2);
        true
    };
    let result = dogbox(
        &mut residual,
        array![2.].view(),
        None,
        &options,
        Some(&mut jacobian),
        Some(&mut stop),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success && result.history.is_empty());
    assert_eq!(result.gradient_norm, None);
    assert!((result.point[0] - 1.2).abs() < 1e-14);
    assert_eq!(
        (result.inlier_count, result.outlier_count),
        (Some(2), Some(1))
    );
    Ok(())
}

/// A small final step needs a new Jacobian even if the last trial spent the budget.
#[test]
fn denied_stationarity_check_cannot_claim_success() -> Result<()> {
    let mut options = DogboxOptions::default();
    options.common.max_iterations = 1;
    options.common.max_evaluations = Some(4);
    options.common.step_tolerance = 1.;
    let result = dogbox(
        &mut |x: ArrayView1<'_, f64>| Ok(array![x[0] - 0.25]),
        array![0.].view(),
        None,
        &options,
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success && result.gradient_norm.is_none());
    assert_eq!(result.counts.objective, 4);
    assert!((result.point[0] - 0.25).abs() < 1e-10);
    Ok(())
}

/// Finite residuals and Jacobians can still produce an overflowing cost gradient.
#[test]
fn overflowing_gradient_is_unavailable() -> Result<()> {
    let result = dogbox(
        &mut |x: ArrayView1<'_, f64>| Ok(array![2. + 1e308 * x[0]]),
        array![0.].view(),
        None,
        &DogboxOptions::default(),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![[1e308]])),
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success && result.gradient_norm.is_none());
    Ok(())
}
