//! Check active-set fits, their optimality evidence and their work counts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::linear_least_squares::{
    LinearLeastSquares, LinearLeastSquaresOptions, bounded_least_squares, nonnegative_least_squares,
};
use designopt_point::{EvaluationCounts, OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, Axis, array};
use serde_json::Value;

/// Read a finite vector from the reference inputs.
fn vector(raw: &Value) -> Array1<f64> {
    Array1::from_iter(raw.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
}

/// Compare one scalar under the rounding allowance in the vector description.
fn close(actual: f64, expected: &Value) {
    let expected = expected.as_f64().unwrap();
    assert!(
        (actual - expected).abs() <= 2e-14 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

/// Compare a vector component by component, including the shape.
fn close_vector(actual: &Array1<f64>, expected: &Value) {
    let expected = expected.as_array().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (&value, reference) in actual.iter().zip(expected) {
        close(value, reference);
    }
}

/// Check the selected bound, contact point, minimum-norm solution and final certificate.
#[test]
fn active_sets_match_designoptpy() {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G094-linear-least-squares.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let rows = case["A"].as_array().unwrap();
        let a = Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
            rows[i][j].as_f64().unwrap()
        });
        let b = vector(&case["b"]);
        let mut options = LinearLeastSquaresOptions::default();
        if let Some(cap) = case["options"]["max_iterations"].as_u64() {
            options.max_iterations = cap as usize;
        }
        if let Some(tol) = case["options"]["tolerance"].as_f64() {
            options.tolerance = tol;
        }
        let fit = if case.get("lower").is_some() {
            bounded_least_squares(
                a.view(),
                b.view(),
                vector(&case["lower"]).view(),
                vector(&case["upper"]).view(),
                &options,
                None,
            )
        } else {
            nonnegative_least_squares(a.view(), b.view(), &options, None)
        };
        if let Some(error) = case["error"].as_str() {
            assert!(matches!(fit, Err(DesignOptError::InvalidInput(message)) if message == error));
            continue;
        }
        let fit = fit.unwrap();
        assert_eq!(case["status"], fit.status.as_str());
        assert_eq!(fit.status, fit.solver_status);
        assert_eq!(case["success"], fit.success);
        assert_eq!(case["feasible"], fit.feasible.unwrap());
        assert_eq!(case["n_iterations"], fit.n_iterations);
        assert_eq!(case["kkt_satisfied"], fit.kkt_satisfied);
        assert_eq!(
            fit.counts,
            EvaluationCounts {
                gradient: case["counts"]["gradient"].as_u64().unwrap() as usize,
                subproblems: case["counts"]["subproblems"].as_u64().unwrap() as usize,
                ..Default::default()
            }
        );
        close_vector(&fit.point, &case["point"]);
        close_vector(&fit.final_residuals, &case["final_residuals"]);
        close(fit.objective_value, &case["objective_value"]);
        if case["kkt_violation"]["state"] == "unavailable" {
            assert_eq!(fit.kkt_violation, None);
        } else {
            close(fit.kkt_violation.unwrap(), &case["kkt_violation"]);
        }

        let history = case["history"].as_array().unwrap();
        assert_eq!(fit.history.len(), history.len());
        for (step, expected) in fit.history.iter().zip(history) {
            assert!(fit.model.bounds().contains(step.point.view()));
            assert_eq!(expected["iteration"], step.iteration);
            for (index, key) in [
                (step.entering_variable, "entering_variable"),
                (step.blocking_variable, "blocking_variable"),
            ] {
                if expected[key]["state"] == "unavailable" {
                    assert_eq!(index, None);
                } else {
                    assert_eq!(expected[key], index.unwrap());
                }
            }
            close_vector(&step.point, &expected["point"]);
            close(step.objective_value, &expected["objective_value"]);
            close(step.step_fraction, &expected["step_fraction"]);
            close(step.kkt_violation, &expected["kkt_violation"]);
        }
    }
}

/// Recover the published full-rank and rank-one minima, including zero columns.
#[test]
fn linear_more_garbow_hillstrom_minima() {
    for number in 32..=34 {
        let case = more_garbow_hillstrom(number).unwrap();
        let n = case.design.len();
        // The residual at zero is -b. Unit vectors give the shifted columns of A.
        let b = -case.problem.residual(Array1::zeros(n).view()).unwrap();
        let mut a = Array2::zeros((b.len(), n));
        for (j, e) in Array2::eye(n).outer_iter().enumerate() {
            a.column_mut(j)
                .assign(&(case.problem.residual(e).unwrap() + &b));
        }
        let fit = bounded_least_squares(
            a.view(),
            b.view(),
            Array1::from_elem(n, f64::NEG_INFINITY).view(),
            Array1::from_elem(n, f64::INFINITY).view(),
            &Default::default(),
            None,
        )
        .unwrap();
        assert_eq!(
            fit.status,
            OptimizationStatus::Optimal,
            "problem {number}: {fit:?}"
        );
        assert!((fit.objective_value - case.value).abs() < 1e-13);
        let value = fit
            .model
            .objective(fit.point.view().insert_axis(Axis(0)))
            .unwrap();
        assert_eq!(value[0], fit.objective_value);
    }
}

/// A callback sees all completed records and can override an optimality certificate.
#[test]
fn stop_at_optimum_without_history() {
    let mut observed = Vec::new();
    let options = LinearLeastSquaresOptions {
        history_limit: Some(0),
        ..Default::default()
    };
    let fit = nonnegative_least_squares(
        Array2::eye(2).view(),
        array![2., 1.].view(),
        &options,
        Some(&mut |record| {
            observed.push((record.iteration, record.counts.gradient));
            record.iteration == 2
        }),
    )
    .unwrap();
    assert_eq!(observed, [(1, 2), (2, 3)]);
    assert!(fit.history.is_empty());
    assert_eq!(fit.status, OptimizationStatus::Stopped);
    assert!(fit.kkt_satisfied && !fit.success);
}

/// Invalid solver settings and model shapes cannot enter the active-set loop.
#[test]
fn validate_coefficients_bounds_and_options() {
    let bounds = PointBounds::unbounded(2).unwrap();
    assert!(LinearLeastSquares::new(array![[1., f64::NAN]], array![1.], bounds.clone()).is_err());
    assert!(LinearLeastSquares::new(array![[1.]], array![1.], bounds.clone()).is_err());
    assert!(LinearLeastSquares::new(Array2::zeros((0, 2)), Array1::zeros(0), bounds).is_err());
    for options in [
        LinearLeastSquaresOptions {
            tolerance: f64::INFINITY,
            ..Default::default()
        },
        LinearLeastSquaresOptions {
            history_stride: 0,
            ..Default::default()
        },
    ] {
        assert!(options.validate().is_err());
    }
    assert!(
        bounded_least_squares(
            array![[1.]].view(),
            array![1.].view(),
            array![2.].view(),
            array![1.].view(),
            &Default::default(),
            None
        )
        .is_err()
    );
}
