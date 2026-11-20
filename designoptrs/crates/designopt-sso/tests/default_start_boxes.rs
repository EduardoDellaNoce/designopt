//! Protect the default start boxes of box trimming and box leanness, which DesignOptPy uses without a candidate box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_sso::{
    TrimOptions, leanness_bounding_box, make_box_lean, trim_box, trimming_bounding_box,
};
use ndarray::{Array1, Array2, array};
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Convert a JSON list of numbers into a vector.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| item.as_f64().expect("number"))
        .collect()
}

/// Convert a JSON list of zero-based indices into a vector.
fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| item.as_u64().expect("index") as usize)
        .collect()
}

/// Assert that a box matches a JSON `{lower, upper}` record within absolute `1e-12`.
fn assert_box(actual: &DesignBox, expected: &Value, context: &str) {
    for (values, key) in [(actual.lower(), "lower"), (actual.upper(), "upper")] {
        let wanted = numbers(&expected[key]);
        assert_eq!(values.len(), wanted.len(), "{context} {key}");
        for (value, target) in values.iter().zip(&wanted) {
            assert!(
                (value - target).abs() <= 1e-12,
                "{context} {key}: {values} != {wanted:?}"
            );
        }
    }
}

/// Trimming from the strict box of all rows and leanness from the relaxed box of the kept rows reproduce the
/// DesignOptPy results without a start box: the default boxes, the trimmed box, its measure, its pass count,
/// its completion, its residual count, and the lean box. Tolerance: absolute `1e-12`; counts compare exactly.
///
/// Regression: Rust callers cannot reproduce the DesignOptPy default start boxes.
#[test]
fn default_start_boxes_match_the_python_reference_vectors() -> Result<()> {
    let vector = reference_vector("G009-default-start-boxes.json");
    let cases = vector["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let rows: Vec<Vec<f64>> = case["samples"]
            .as_array()
            .expect("rows")
            .iter()
            .map(numbers)
            .collect();
        let samples = Array2::from_shape_vec(
            (rows.len(), rows[0].len()),
            rows.into_iter().flatten().collect(),
        )
        .expect("rectangular samples");
        let keep: Array1<bool> = case["keep"]
            .as_array()
            .expect("keep")
            .iter()
            .map(|flag| flag.as_bool().expect("flag"))
            .collect();
        let orders: Vec<Vec<usize>> = case["trimming_orders"]
            .as_array()
            .expect("orders")
            .iter()
            .map(indices)
            .collect();
        let trim_start = trimming_bounding_box(samples.view())?;
        assert_box(&trim_start, &case["trimming_start_box"], name);
        let trimmed = trim_box(
            samples.view(),
            keep.view(),
            &orders,
            &trim_start,
            &TrimOptions::default(),
        )?;
        let expected = &case["trim"];
        assert_box(&trimmed.candidate_box, &expected["candidate_box"], name);
        let measure = expected["measure"].as_f64().expect("measure");
        assert!(
            (trimmed.measure - measure).abs() <= 1e-12,
            "{name}: {}",
            trimmed.measure
        );
        assert_eq!(
            trimmed.passes_completed as u64,
            expected["passes_completed"].as_u64().expect("passes"),
            "{name}"
        );
        assert_eq!(
            trimmed.search_complete,
            expected["search_complete"].as_bool().expect("flag"),
            "{name}"
        );
        assert_eq!(
            trimmed.residual_exclusions as u64,
            expected["residual_exclusions"].as_u64().expect("count"),
            "{name}"
        );
        let lean_start = leanness_bounding_box(samples.view(), keep.view())?;
        assert_box(&lean_start, &case["leanness_start_box"], name);
        let lean = make_box_lean(
            samples.view(),
            keep.view(),
            &indices(&case["leanness_order"]),
            &lean_start,
            0.5,
        )?;
        assert_box(&lean, &case["lean_box"], name);
    }
    Ok(())
}

/// Leanness without a start box needs a kept row, because the relaxed box grows from the kept rows.
///
/// Regression: an all-false keep mask gives a start box instead of an input error.
#[test]
fn leanness_bounding_box_needs_a_kept_row() {
    let samples = array![[0.0, 0.0], [1.0, 1.0]];
    let keep = array![false, false];
    assert!(matches!(
        leanness_bounding_box(samples.view(), keep.view()),
        Err(DesignOptError::InvalidInput(_))
    ));
}
