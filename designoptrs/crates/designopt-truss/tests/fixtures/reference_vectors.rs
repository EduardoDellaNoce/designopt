//! Read the reference-vector files of this crate and compare results with their values.
//!
//! The files are strict JSON. A nonfinite number is the tag
//! `{"state": "nonfinite", "value": "nan" | "positive_infinity" | "negative_infinity"}`.
//! `tests/data/SOURCE-LICENSE.txt` names the DesignOptPy function that wrote each file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "each test file uses only some of these helpers")]

use std::path::Path;

use ndarray::{Array2, ArrayView2};
use serde_json::Value;

/// Read one file of `tests/data/reference-vectors` as JSON.
pub fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Decode one number: a JSON number or a nonfinite tag.
pub fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        _ => panic!("unknown nonfinite value {value}"),
    }
}

/// Decode a JSON list of numbers or nonfinite tags.
pub fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("list of numbers")
        .iter()
        .map(number)
        .collect()
}

/// Decode a JSON list of equally long rows of numbers or nonfinite tags.
pub fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .expect("list of rows")
        .iter()
        .map(numbers)
        .collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.into_iter().flatten().collect())
        .expect("rectangular matrix")
}

/// Decode a JSON list of equally long rows of Booleans.
pub fn boolean_matrix(value: &Value) -> Array2<bool> {
    let rows: Vec<Vec<bool>> = value
        .as_array()
        .expect("list of rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row of Booleans")
                .iter()
                .map(|item| item.as_bool().expect("Boolean"))
                .collect()
        })
        .collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.into_iter().flatten().collect())
        .expect("rectangular matrix")
}

/// Decode a JSON list of equally long rows of zero-based indices.
pub fn index_matrix(value: &Value) -> Array2<usize> {
    let rows: Vec<Vec<usize>> = value
        .as_array()
        .expect("list of rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row of indices")
                .iter()
                .map(|item| usize::try_from(item.as_u64().expect("index")).expect("usize index"))
                .collect()
        })
        .collect();
    let columns = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), columns), rows.into_iter().flatten().collect())
        .expect("rectangular matrix")
}

/// Assert `|actual - expected| <= atol + rtol * |expected|` for every finite expected value.
/// Infinities compare exactly, with their sign. NaN must be at the same positions.
pub fn assert_values_close(
    actual: impl IntoIterator<Item = f64>,
    expected: &[f64],
    rtol: f64,
    atol: f64,
    context: &str,
) {
    let actual: Vec<f64> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len(), "{context}: value count");
    for (index, (value, target)) in actual.iter().zip(expected).enumerate() {
        let agrees = if target.is_nan() {
            value.is_nan()
        } else if target.is_infinite() {
            value == target
        } else {
            value.is_finite() && (value - target).abs() <= atol + rtol * target.abs()
        };
        assert!(
            agrees,
            "{context}[{index}]: actual {value}, expected {target}"
        );
    }
}

/// Assert that two matrices have one shape and close values (see `assert_values_close`).
pub fn assert_matrix_close(
    actual: ArrayView2<'_, f64>,
    expected: ArrayView2<'_, f64>,
    rtol: f64,
    atol: f64,
    context: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{context}: shape");
    let expected: Vec<f64> = expected.iter().copied().collect();
    assert_values_close(actual.iter().copied(), &expected, rtol, atol, context);
}
