//! Check Broyden's secant decisions, evidence and residual row accounting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::broyden::{BroydenOptions, BroydenUpdate, broyden};
use designopt_point::{
    EquationOptions, EquationProblem, EvaluationBudget, OptimizationStatus, PointBounds,
};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn row(data: &Value) -> Array1<f64> {
    Array1::from_iter(data.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
}

/// Pin the distinct second steps, numerical restart and interrupted restart to the Python runs.
#[test]
fn secant_searches_match_designoptpy() -> Result<()> {
    let vector: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G096-broyden.json")).unwrap();
    for case in vector["cases"].as_array().unwrap() {
        let update = BroydenUpdate::from_name(case["update"].as_str().unwrap());
        if case["error"] == "update" {
            assert!(update.is_none());
            continue;
        }
        let options = BroydenOptions {
            common: EquationOptions {
                max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
                max_evaluations: Some(case["max_evaluations"].as_u64().unwrap() as usize),
                ..Default::default()
            },
            update: update.unwrap(),
            max_backtracks: case["max_backtracks"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let c = row(&case["coefficient"]);
        let mut residual = |x: ArrayView1<'_, f64>| Ok(&x - 1.0 + &c * x.mapv(|v| v * v));
        let mut jacobian = |x: ArrayView1<'_, f64>| Ok(Array2::from_diag(&(1.0 + 2.0 * &c * x)));
        let mut problem = EquationProblem::new(
            &mut residual,
            row(&case["initial_design"]),
            Some(&mut jacobian),
            None,
            Default::default(),
        )?;
        let result = broyden(&mut problem, &options, None)?;
        assert_eq!(result.status.as_str(), case["status"]);
        assert_eq!(result.success, case["success"]);
        assert_eq!(result.n_iterations, case["n_iterations"]);
        assert_eq!(result.counts.objective, case["counts"]["objective"]);
        assert_eq!(
            result.counts.objective_batches,
            case["counts"]["objective_batches"]
        );
        assert_eq!(result.counts.gradient, case["counts"]["gradient"]);
        assert_eq!(result.counts.subproblems, case["counts"]["subproblems"]);
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.history.len(), history.len());
        for (trial, expected) in result.history.iter().zip(history) {
            assert_eq!(trial.update.as_str(), case["update"]);
            assert_eq!(trial.step_size, expected["step_size"]);
            assert_eq!(trial.trials, expected["trials"]);
            assert_eq!(trial.updated, expected["updated"]);
            assert_eq!(trial.restarted, expected["restarted"]);
        }
        let close = |actual: f64, expected: f64| {
            let tolerance = if result.history.iter().any(|r| r.restarted) {
                1e-10
            } else {
                1e-12 * expected.abs()
            };
            assert!(
                (actual - expected).abs() <= tolerance,
                "{actual} differs from {expected}"
            );
        };
        for (&value, reference) in result.point.iter().zip(row(&case["point"])) {
            close(value, reference);
        }
        close(
            result.residual_norm.unwrap(),
            case["residual_norm"].as_f64().unwrap(),
        );
        if case["gradient_norm"]["state"] == "unavailable" {
            assert_eq!(result.gradient_norm, None);
        } else {
            close(
                result.gradient_norm.unwrap(),
                case["gradient_norm"].as_f64().unwrap(),
            );
        }
    }
    Ok(())
}

/// Both updates recover the Moré-Garbow-Hillstrom roots with numerical Jacobians.
#[test]
fn reference_roots_with_thinned_history() -> Result<()> {
    for number in [7, 13, 30, 31] {
        let case = more_garbow_hillstrom(number)?;
        for update in BroydenUpdate::ALL {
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
            let options = BroydenOptions {
                update,
                common: EquationOptions {
                    retain_derivatives: false,
                    history_limit: Some(1),
                    ..Default::default()
                },
                ..Default::default()
            };
            let result = broyden(&mut problem, &options, None)?;
            assert_eq!(
                result.status,
                OptimizationStatus::Converged,
                "{number} {update:?} {}",
                result.message
            );
            assert!(result.success);
            assert_eq!(result.counts.objective, rows);
            assert_eq!(result.history.len(), 1);
            assert!(result.history[0].model.is_none());
            assert_eq!(result.history[0].iteration, result.n_iterations);
            // Powell singular has quadratic residuals along the null space at the root.
            let tolerance = if number == 13 { 1e-4 } else { 1e-7 };
            assert!(
                result
                    .point
                    .iter()
                    .zip(&case.design)
                    .all(|(&x, &target)| (x - target).abs() <= tolerance)
            );
            assert!(
                case.problem
                    .residual(result.point.view())?
                    .iter()
                    .all(|r| r.abs() <= options.common.residual_tolerance)
            );
        }
    }
    Ok(())
}

/// A five percent increase passes only with enough allowance after the step penalty.
#[test]
fn nonmonotone_search_tests_both_terms() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1.0 + 1.05 * x[0].powi(2)]);
    let mut jacobian = |x: ArrayView1<'_, f64>| Ok(array![[1.0 + 2.1 * x[0]]]);
    let mut problem = EquationProblem::new(
        &mut residual,
        array![0.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    for (initial_allowance, sufficient_decrease, expected) in
        [(0.1, 1e-4, 1.0), (0.04, 1e-4, 0.5), (0.1, 0.1, 0.5)]
    {
        let options = BroydenOptions {
            common: EquationOptions {
                max_iterations: 1,
                ..Default::default()
            },
            initial_allowance,
            sufficient_decrease,
            ..Default::default()
        };
        assert_eq!(
            broyden(&mut problem, &options, None)?.point,
            array![expected]
        );
    }
    Ok(())
}

/// A relative denominator below the threshold preserves the previous model.
#[test]
fn small_denominator_skips_the_update() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0] * x[0] - 99.0]);
    let mut jacobian = |x: ArrayView1<'_, f64>| Ok(array![[2.0 * x[0]]]);
    let mut problem = EquationProblem::new(
        &mut residual,
        array![10.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    let options = BroydenOptions {
        common: EquationOptions {
            max_iterations: 2,
            ..Default::default()
        },
        update_tolerance: 1e-4,
        ..Default::default()
    };
    let result = broyden(&mut problem, &options, None)?;
    assert!(!result.history[0].updated);
    assert_eq!(result.history[1].model, Some(array![[20.0]]));
    Ok(())
}

/// Bound-blocked descent needs fresh, in-box probes before the non-root verdict.
#[test]
fn stationarity_at_a_bound_requires_a_fresh_check() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| {
        assert!((0.0..=2.0).contains(&x[0]));
        Ok(array![x[0] + 1.0])
    };
    let bounds = PointBounds::new(array![0.0], array![2.0])?;
    let mut problem = EquationProblem::new(
        &mut residual,
        array![1.0],
        None,
        Some(bounds),
        Default::default(),
    )?;
    let result = broyden(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::ResidualStationary);
    assert!(!result.success);
    assert_eq!(result.residual_norm, Some(1.0));
    assert_eq!(result.gradient_norm, Some(0.0));
    assert_eq!(result.counts.gradient, 2);
    Ok(())
}

/// At zero the fresh analytic Jacobian confirms stationarity despite a nonzero secant slope.
#[test]
fn numerical_restart_confirms_stationarity_with_analytic_derivatives() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0].powi(2) + 1.0]);
    let mut calls = Vec::new();
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        calls.push(x[0]);
        Ok(array![[2.0 * x[0]]])
    };
    let mut problem = EquationProblem::new(
        &mut residual,
        array![1.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    let options = BroydenOptions {
        max_backtracks: 0,
        ..Default::default()
    };
    let result = broyden(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::ResidualStationary);
    assert_eq!(calls, [1.0, 0.0]);
    assert_eq!(result.counts.gradient, 3);
    assert_eq!(result.gradient_norm, Some(0.0));
    assert_eq!(result.residual_norm, Some(1.0));
    Ok(())
}

/// Initial denial, interrupted searches and a callback at a root keep distinct evidence.
#[test]
fn callback_precedes_root_only_after_a_completed_search() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1.0]]);
    let mut problem = EquationProblem::new(
        &mut residual,
        array![1.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    for limit in 0..=2 {
        problem.evaluation_budget = EvaluationBudget { total: Some(limit) };
        let mut calls = 0;
        let result = broyden(
            &mut problem,
            &Default::default(),
            Some(&mut |record| {
                calls += 1;
                assert_eq!(record.counts.objective, 2);
                true
            }),
        )?;
        assert_eq!(result.counts.objective, limit);
        assert!(!result.success);
        assert_eq!(calls, result.n_iterations);
        if limit == 2 {
            assert_eq!(result.status, OptimizationStatus::Stopped);
            assert_eq!(result.residual_norm, Some(0.0));
            assert_eq!(calls, 1);
        } else {
            assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
            assert_eq!(result.residual_norm, (limit == 1).then_some(1.0));
            assert_eq!(calls, 0);
        }
    }
    Ok(())
}

/// A nonrepresentable gradient cannot support a stationary non-root claim.
#[test]
fn unavailable_gradient_is_a_numerical_error() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| Ok(array![1e200 * x[0]]);
    let mut jacobian = |_: ArrayView1<'_, f64>| Ok(array![[1e200]]);
    let mut problem = EquationProblem::new(
        &mut residual,
        array![1.0],
        Some(&mut jacobian),
        None,
        Default::default(),
    )?;
    let result = broyden(&mut problem, &Default::default(), None)?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert_eq!(result.gradient_norm, None);
    Ok(())
}

/// Reject invalid controls before the first callback.
#[test]
fn validate_secant_and_search_options() {
    for (name, options) in [
        (
            "initial_allowance",
            BroydenOptions {
                initial_allowance: 0.0,
                ..Default::default()
            },
        ),
        (
            "sufficient_decrease",
            BroydenOptions {
                sufficient_decrease: f64::INFINITY,
                ..Default::default()
            },
        ),
        (
            "update_tolerance",
            BroydenOptions {
                update_tolerance: 1.0,
                ..Default::default()
            },
        ),
        (
            "update_tolerance",
            BroydenOptions {
                update_tolerance: f64::NAN,
                ..Default::default()
            },
        ),
    ] {
        assert!(options.validate().unwrap_err().to_string().contains(name));
    }
}
