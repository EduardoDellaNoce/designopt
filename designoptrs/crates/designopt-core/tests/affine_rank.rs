//! Protect the affine-rank test that DesignOptPy and the point-matrix convex hull share.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, compute_affine_rank};
use ndarray::{Array2, array};
use serde_json::Value;
use std::path::Path;

/// Decode a point matrix with the shape that the case states, so a matrix without rows keeps its width.
fn points(case: &Value) -> Array2<f64> {
    let shape: Vec<usize> = case["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|size| size.as_u64().unwrap() as usize)
        .collect();
    let rows = case["points"].as_array().unwrap();
    assert_eq!(rows.len(), shape[0]);
    Array2::from_shape_fn((shape[0], shape[1]), |(i, j)| rows[i][j].as_f64().unwrap())
}

/// `compute_affine_rank` returns the rank of every DesignOptPy reference case exactly, and None for the
/// unavailable cases (an overflowing length, an overflowing offset, and an infinite singular value of finite
/// offsets). The comparison is exact, as the file description states.
///
/// Regression: a rank that ignores overflow, counts rounding-level directions, or reports an unavailable rank
/// as zero.
#[test]
fn affine_rank_matches_designoptpy_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G170-affine-rank.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let expected = match case["rank"].as_u64() {
            Some(rank) => Some(rank as usize),
            None => {
                assert_eq!(case["rank"]["state"], "unavailable", "{name}");
                None
            }
        };
        assert_eq!(
            compute_affine_rank(points(case).view()).unwrap(),
            expected,
            "{name}"
        );
    }
}

/// `compute_affine_rank` rejects a matrix without columns and a matrix with a NaN or an infinite entry.
///
/// Regression: a nonfinite point accepted as an unavailable rank, or a matrix without coordinates given rank 0.
#[test]
fn affine_rank_rejects_nonfinite_points() {
    for invalid in [
        Array2::<f64>::zeros((2, 0)),
        array![[0.0, f64::NAN], [1.0, 0.0]],
        array![[f64::INFINITY], [0.0]],
    ] {
        let result = compute_affine_rank(invalid.view());
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{result:?}"
        );
    }
}
