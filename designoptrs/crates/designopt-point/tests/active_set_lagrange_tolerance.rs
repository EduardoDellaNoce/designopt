//! Protect the separate multiplier-sign tolerance of the native active-set quadratic solver.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::DesignOptError;
use designopt_point::programming::{
    ActiveSetOptions, ProgramBounds, QuadraticProgram, solve_quadratic_program,
};
use ndarray::{Array1, Array2};
use serde_json::Value;

/// Read a JSON number array as an owned vector.
fn numbers(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(|entry| entry.as_f64().expect("JSON number"))
        .collect()
}

/// A stated `lagrange_tolerance` decides whether the solver releases an active bound with a negative multiplier.
///
/// The cases come from `tests/data/reference-vectors/G077-lagrange-tolerance.json`, which DesignOptPy wrote.
/// The program is `min x^2 - 2 x` on `[0, 4]` from `x = 0`. The lower bound starts active with severity `0.5`.
/// A tolerance of `1e-10` releases it and reaches `optimal` at `x = 1`. A tolerance of `1` keeps it, and the
/// final certificate of `x = 0` fails with `numerical_error`. The status must match exactly, and the point
/// within the absolute tolerance `1e-12`.
///
/// Regression: the multiplier-sign test ignores its own tolerance, so a caller cannot keep a slightly
/// negative multiplier.
#[test]
fn lagrange_tolerance_decides_the_release_of_a_negative_multiplier() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G077-lagrange-tolerance.json");
    let text = std::fs::read_to_string(&path).expect("reference vector file");
    let document: Value = serde_json::from_str(&text).expect("strict JSON");
    let model = &document["program"];
    let rows: Vec<Array1<f64>> = model["quadratic"]
        .as_array()
        .expect("quadratic rows")
        .iter()
        .map(numbers)
        .collect();
    let n = rows.len();
    let quadratic = Array2::from_shape_fn((n, n), |(i, j)| rows[i][j]);
    let mut program = QuadraticProgram::new(
        quadratic,
        numbers(&model["linear"]),
        ProgramBounds::new(numbers(&model["lower"]), numbers(&model["upper"])).unwrap(),
    )
    .unwrap();
    program.constant = model["constant"].as_f64().expect("constant");
    let start = numbers(&model["initial_point"]);
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 2);
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let options = ActiveSetOptions {
            lagrange_tolerance: case["lagrange_tolerance"].as_f64().expect("tolerance"),
            ..Default::default()
        };
        let result = solve_quadratic_program(&program, start.view(), &options).unwrap();
        let expected = &case["expected"];
        assert_eq!(
            result.status.as_str(),
            expected["status"].as_str().expect("status"),
            "{name}: {result:#?}"
        );
        let point = numbers(&expected["point"]);
        assert_eq!(result.point.len(), point.len(), "{name}");
        for (actual, wanted) in result.point.iter().zip(point.iter()) {
            assert!(
                (actual - wanted).abs() <= 1e-12,
                "{name}: {actual} != {wanted}"
            );
        }
    }
}

/// The solver rejects a zero, negative, or nonfinite `lagrange_tolerance` before it solves.
///
/// Regression: an invalid tolerance reaches the solve.
#[test]
fn lagrange_tolerance_must_be_finite_and_positive() {
    let program = QuadraticProgram::new(
        Array2::from_elem((1, 1), 1.0),
        Array1::from_elem(1, -2.0),
        ProgramBounds::new(Array1::zeros(1), Array1::from_elem(1, 4.0)).unwrap(),
    )
    .unwrap();
    let start = Array1::zeros(1);
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let options = ActiveSetOptions {
            lagrange_tolerance: value,
            ..Default::default()
        };
        let result = solve_quadratic_program(&program, start.view(), &options);
        assert!(
            matches!(&result, Err(DesignOptError::InvalidInput(message))
                if message == "lagrange_tolerance must be finite and positive"),
            "{value}: {result:?}"
        );
    }
}
