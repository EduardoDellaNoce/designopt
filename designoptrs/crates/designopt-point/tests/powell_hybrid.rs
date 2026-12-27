//! Check Powell hybrid trials, Jacobian refreshes and root evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::powell_hybrid::{PowellHybridIteration, PowellHybridOptions, powell_hybrid};
use designopt_point::{EquationOptions, EquationProblem, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use serde_json::Value;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs(),
        "{actual} differs from {expected}"
    );
}

fn check_optional(actual: Option<f64>, expected: &Value) {
    if expected["state"] == "unavailable" {
        assert_eq!(actual, None);
    } else {
        close(actual.unwrap(), expected.as_f64().unwrap());
    }
}

/// A rejected secant, a rounded tie and a clipped step require different refreshes.
#[test]
fn hybrid_trials_match_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G095-powell-hybrid.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let start = array![case["initial_design"][0].as_f64().unwrap()];
        let mut linear = |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1.0]);
        let mut quadratic = |x: ArrayView1<'_, f64>| Ok(array![1.0 + x[0].powi(2)]);
        let mut jacobian = |x: ArrayView1<'_, f64>| Ok(array![[2.0 * x[0]]]);
        let mut problem = match case["residual"].as_str().unwrap() {
            "x - 1" => {
                let bounds = PointBounds::new(
                    array![case["lower"][0].as_f64().unwrap()],
                    array![case["upper"][0].as_f64().unwrap()],
                )?;
                EquationProblem::new(&mut linear, start, None, Some(bounds), Default::default())?
            }
            "1 + x**2" => EquationProblem::new(
                &mut quadratic,
                start,
                Some(&mut jacobian),
                None,
                Default::default(),
            )?,
            other => panic!("Unknown residual {other}"),
        };
        let options = PowellHybridOptions {
            common: EquationOptions {
                max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
                max_evaluations: Some(case["max_evaluations"].as_u64().unwrap() as usize),
                evaluation_batch_size: Some(
                    case["evaluation_batch_size"].as_u64().unwrap() as usize
                ),
                ..Default::default()
            },
            initial_radius: case["initial_radius"].as_f64().unwrap(),
            restart_after: case["restart_after"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let outcome = powell_hybrid(&mut problem, &options, None);
        if let Some(error) = case["error"].as_str() {
            assert!(outcome.unwrap_err().to_string().contains(error));
            continue;
        }
        let result = outcome?;
        assert_eq!(result.status.as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        let counts = &case["counts"];
        assert_eq!(result.counts.objective, counts["objective"]);
        assert_eq!(result.counts.objective_batches, counts["objective_batches"]);
        assert_eq!(result.counts.gradient, counts["gradient"]);
        assert_eq!(result.counts.subproblems, counts["subproblems"]);
        close(result.point[0], case["point"][0].as_f64().unwrap());
        close(
            result.final_residuals.unwrap()[0],
            case["final_residuals"][0].as_f64().unwrap(),
        );
        check_optional(result.residual_norm, &case["residual_norm"]);
        check_optional(result.gradient_norm, &case["gradient_norm"]);

        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (trial, expected) in result.history.iter().zip(history) {
            assert_eq!(trial.iteration, expected["iteration"]);
            assert_eq!(trial.jacobian_refreshed, expected["jacobian_refreshed"]);
            assert_eq!(trial.step_accepted, expected["step_accepted"]);
            for (value, target) in [
                (trial.point[0], &expected["point"][0]),
                (
                    trial.jacobian.as_ref().unwrap()[[0, 0]],
                    &expected["jacobian"][0][0],
                ),
                (trial.scale[0], &expected["scale"][0]),
                (trial.trust_radius, &expected["trust_radius"]),
                (trial.next_trust_radius, &expected["next_trust_radius"]),
                (trial.trial_point[0], &expected["trial_point"][0]),
                (trial.trial_residuals[0], &expected["trial_residuals"][0]),
            ] {
                close(value, target.as_f64().unwrap());
            }
            check_optional(trial.agreement_ratio, &expected["agreement_ratio"]);
            check_optional(trial.trial_gradient_norm, &expected["trial_gradient_norm"]);
        }
    }
    Ok(())
}

/// A small model gradient near the Powell singular root must allow productive steps.
#[test]
fn helical_valley_and_powell_singular_reach_checked_roots() -> Result<()> {
    for number in [7, 13] {
        let case = more_garbow_hillstrom(number)?;
        let mut rows = 0;
        let mut residual = |x: ArrayView1<'_, f64>| {
            rows += 1;
            case.problem.residual(x)
        };
        let mut problem = EquationProblem::new(
            &mut residual,
            case.problem.initial_design.clone(),
            None,
            None,
            Default::default(),
        )?;
        let result = powell_hybrid(&mut problem, &Default::default(), None)?;
        assert_eq!(
            result.status,
            OptimizationStatus::Converged,
            "{}",
            result.message
        );
        assert!(result.success && result.residual_norm.unwrap() <= 1e-8);
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|v| v.abs() <= 1e-4)
        );
        assert_eq!(rows, result.counts.objective);
        assert!(result.counts.gradient < result.n_iterations);
    }
    Ok(())
}

/// The scaled sphere intersects the second leg halfway between its endpoints.
#[test]
fn dogleg_turns_toward_newton() -> Result<()> {
    let matrix = array![[3.0, 4.0], [0.0, 3.0]];
    let mut residual = |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + array![-1.0, 4.0 / 3.0]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(matrix.clone());
    let mut problem = EquationProblem::new(
        &mut residual,
        array![0.0, 0.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    let options = PowellHybridOptions {
        initial_radius: 389_f64.sqrt() / 9.0,
        common: EquationOptions {
            max_iterations: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = powell_hybrid(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert_eq!(result.counts.subproblems, 1);
    // In scaled coordinates the endpoints are (1, 0) and (25/9, -20/9).
    close(3.0 * result.point[0], 17.0 / 9.0);
    close(5.0 * result.point[1], -10.0 / 9.0);
    Ok(())
}

/// A non-root must have a fresh counted check even when its residual rounds to one.
#[test]
fn stationary_nonroot_requires_a_checked_gradient() -> Result<()> {
    for analytic in [true, false] {
        let mut residual = |x: ArrayView1<'_, f64>| Ok(array![1.0 + x[0].powi(2)]);
        let mut checks = Vec::new();
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            checks.push(x[0]);
            Ok(array![[2.0 * x[0]]])
        };
        let mut problem = EquationProblem::new(
            &mut residual,
            array![0.1],
            if analytic { Some(&mut jacobian) } else { None },
            None,
            Default::default(),
        )?;
        let result = powell_hybrid(&mut problem, &Default::default(), None)?;
        assert_eq!(result.status, OptimizationStatus::ResidualStationary);
        assert!(!result.success && result.gradient_norm.unwrap() <= 1e-8);
        close(result.residual_norm.unwrap(), 1.0);
        if analytic {
            assert_eq!(checks.last(), Some(&result.point[0]));
            assert_eq!(checks.len(), result.counts.gradient);
            close(result.gradient_norm.unwrap(), (2.0 * result.point[0]).abs());
        }
    }
    Ok(())
}

/// The callback sees an exact root before the root and iteration-limit tests.
#[test]
fn callback_precedes_root_and_iteration_limit() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1.0]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.0]]);
    let mut problem = EquationProblem::new(
        &mut residual,
        array![0.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    let options = PowellHybridOptions {
        common: EquationOptions {
            max_iterations: 1,
            retain_derivatives: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut stop =
        |trial: &PowellHybridIteration| trial.objective_value == 0.0 && trial.jacobian.is_none();
    let result = powell_hybrid(&mut problem, &options, Some(&mut stop))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success);
    assert_eq!(result.residual_norm, Some(0.0));
    assert_eq!(result.history[0].counts.objective, 2);
    Ok(())
}

/// Finite observations can still overflow the stationarity check.
#[test]
fn unrepresentable_gradient_is_unavailable() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![2.0 + 1e308 * x[0]]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1e308]]);
    let mut problem = EquationProblem::new(
        &mut residual,
        array![0.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    let result = powell_hybrid(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success && result.gradient_norm.is_none());
    assert_eq!(result.counts.subproblems, 0);
    Ok(())
}

/// Trust radii must allow a step and the threshold must force shrinkage on rejection.
#[test]
fn invalid_radius_controls_name_the_field() {
    for (field, options) in [
        (
            "initial_radius",
            PowellHybridOptions {
                initial_radius: f64::INFINITY,
                ..Default::default()
            },
        ),
        (
            "maximum_radius",
            PowellHybridOptions {
                maximum_radius: 0.5,
                ..Default::default()
            },
        ),
        (
            "acceptance_threshold",
            PowellHybridOptions {
                acceptance_threshold: 0.25,
                ..Default::default()
            },
        ),
    ] {
        assert!(options.validate().unwrap_err().to_string().contains(field));
    }
}
