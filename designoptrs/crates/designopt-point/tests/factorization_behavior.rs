//! Inertia, permuted linear solves and trust-region shift calculations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_point::{bunch_kaufman, trust_region_secular_equation};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

fn matrix(rows: &Value) -> Array2<f64> {
    let n = rows.as_array().unwrap().len();
    Array2::from_shape_fn((n, n), |(i, j)| rows[i][j].as_f64().unwrap())
}

fn vector(values: &Value) -> Array1<f64> {
    Array1::from_vec(serde_json::from_value(values.clone()).unwrap())
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-14 * expected.abs(),
        "{actual:e} differs from {expected:e}"
    );
}

fn check_error(error: DesignOptError, expected: &Value) {
    let name = match error {
        DesignOptError::InvalidInput(_) => "ValueError",
        DesignOptError::Numerical(message) if message.contains("zero pivot") => "LinAlgError",
        DesignOptError::Numerical(_) => "FloatingPointError",
        other => panic!("unexpected error: {other}"),
    };
    assert_eq!(name, expected.as_str().unwrap());
}

/// Compare permutations, factors, solves, shift derivatives and errors with DesignOptPy.
#[test]
fn factorization_matches_the_reference_vectors() {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G061-factorization.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        if let Some(step) = case.get("step") {
            match trust_region_secular_equation(
                vector(step).view(),
                matrix(&case["lower_cholesky"]).view(),
                case["radius"].as_f64().unwrap(),
            ) {
                Ok((residual, derivative)) => {
                    close(residual, case["result"][0].as_f64().unwrap());
                    close(derivative, case["result"][1].as_f64().unwrap());
                }
                Err(error) => check_error(error, &case["error"]),
            }
            continue;
        }
        let result = bunch_kaufman(matrix(&case["matrix"]).view());
        if case.get("inertia").is_none() {
            check_error(result.unwrap_err(), &case["error"]);
            continue;
        }
        let factors = result.unwrap();
        assert_eq!(
            serde_json::json!(factors.permutation()),
            case["permutation"]
        );
        assert_eq!(serde_json::json!(factors.inertia()), case["inertia"]);
        for (actual, field) in [
            (factors.lower(), "lower"),
            (factors.block_diagonal(), "block_diagonal"),
        ] {
            let expected = matrix(&case[field]);
            assert_eq!(actual.dim(), expected.dim());
            for (&a, &b) in actual.iter().zip(&expected) {
                close(a, b);
            }
        }
        match factors.solve(vector(&case["rhs"]).view()) {
            Ok(solution) => {
                let expected = vector(&case["solution"]);
                assert_eq!(solution.len(), expected.len());
                for (i, (&a, &b)) in solution.iter().zip(&expected).enumerate() {
                    let absolute = case["solution_absolute_tolerance"][i]
                        .as_f64()
                        .unwrap_or(0.0);
                    assert!(
                        (a - b).abs() <= absolute + 1e-14 * b.abs(),
                        "solution[{i}]: {a:e} differs from {b:e}"
                    );
                }
            }
            Err(error) => check_error(error, &case["error"]),
        }
    }
}

/// Retrying a lost product must restore each right-hand side at its own scale.
#[test]
fn small_and_ordinary_columns_recover_their_individual_scales() {
    let factors = bunch_kaufman(array![[1e100, 1e-100], [1e-100, 0.0]].view()).unwrap();
    let rhs = array![[1e-200, 1.0], [0.0, 0.0]];
    let solution = factors.solve_matrix(rhs.view()).unwrap();
    close(solution[[1, 0]], 1e-100);
    close(solution[[1, 1]], 1e100);
}

/// A later pivot exchange must preserve earlier multipliers and all solution columns.
#[test]
fn symmetric_elimination_preserves_eigenvalue_signs_and_reconstructs_the_matrix() {
    let mut rng = ChaCha8Rng::seed_from_u64(1284);
    for n in [1, 4, 9, 17] {
        let samples = Array2::from_shape_fn((n, n), |_| rng.random_range(-1.0..1.0));
        let matrix = &samples + &samples.t();
        let factors = bunch_kaufman(matrix.view()).unwrap();
        let eigenvalues = DMatrix::from_fn(n, n, |i, j| matrix[[i, j]])
            .symmetric_eigen()
            .eigenvalues;
        let positive = eigenvalues.iter().filter(|&&value| value > 0.0).count();
        let negative = eigenvalues.iter().filter(|&&value| value < 0.0).count();
        assert_eq!(factors.inertia(), (positive, negative, 0));
        let p = factors.permutation();
        let reconstructed = factors
            .lower()
            .dot(factors.block_diagonal())
            .dot(&factors.lower().t());
        for ((i, j), &entry) in reconstructed.indexed_iter() {
            assert!((entry - matrix[[p[i], p[j]]]).abs() < 2e-14);
        }
        let rhs = Array2::from_shape_fn((n, 2), |_| rng.random_range(-1.0..1.0));
        let solution = factors.solve_matrix(rhs.view()).unwrap();
        let residual = matrix.dot(&solution) - rhs;
        assert!(residual.iter().all(|v| v.abs() < 1e-12));
    }
}

/// Invalid shapes, nonfinite data and singular Cholesky endpoints cannot produce a solution.
#[test]
fn invalid_inputs_are_rejected_before_solving() {
    assert!(bunch_kaufman(array![[1., 2.]].view()).is_err());
    assert!(bunch_kaufman(array![[f64::INFINITY]].view()).is_err());
    let factors = bunch_kaufman(array![[1.]].view()).unwrap();
    assert!(factors.solve(array![1., 2.].view()).is_err());
    assert!(factors.solve(array![f64::NAN].view()).is_err());
    assert!(trust_region_secular_equation(array![1.].view(), array![[0.]].view(), 1.).is_err());
    assert!(trust_region_secular_equation(array![1.].view(), array![[1.]].view(), 0.).is_err());
}
