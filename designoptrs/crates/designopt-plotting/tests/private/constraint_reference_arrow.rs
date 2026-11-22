//! Protect the schematic reference arrow and the violation-axis decisions of the constraint progress
//! view against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{reference_arrow, violation_axis};
use crate::progress::coordinate_limits;
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of the crate.
fn vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode one number, including the nonfinite tags of the plan files.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("not a number: {other:?}"),
    }
}

/// Assert relative agreement within `1e-12` (absolute for values below 1).
fn close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{what}: {actual} versus {expected}"
    );
}

/// Every case of `G128-constraint-reference-arrow.json` gives the recorded arrow start,
/// displacement, and visibility (relative `1e-12`, flags exact), the recorded symmetric
/// logarithmic decision and its threshold, and the recorded tolerance-line decision. The SVG holds
/// screen coordinates only, so this test reads the private rules.
///
/// Regression: an arrow drawn below the 0.03 threshold, an arrow that starts at another corner,
/// or a violation axis whose wide-range or tolerance-line decision differs from DesignOptPy.
#[test]
fn constraint_reference_arrow_follows_reference_vectors() {
    let file = vectors("G128-constraint-reference-arrow.json");
    for case in file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let path: Vec<Vec<f64>> = case["path"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row.as_array().unwrap().iter().map(number).collect())
            .collect();
        let lower: Vec<f64> = case["lower"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        let upper: Vec<f64> = case["upper"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect();
        let limits: Vec<(f64, f64)> = (0..2)
            .map(|c| {
                let column: Vec<f64> = path.iter().map(|row| row[c]).collect();
                coordinate_limits(Some(c), lower[c], upper[c], &column, true).unwrap()
            })
            .collect();
        let row = &path[1.min(path.len() - 1)];
        let arrow = reference_arrow(
            [limits[0].0, limits[1].0],
            [limits[0].1 - limits[0].0, limits[1].1 - limits[1].0],
            [row[0], row[1]],
            number(&case["arrow_scale"]),
        );
        for c in 0..2 {
            close(arrow.start[c], number(&case["arrow_start"][c]), name);
            close(
                arrow.displacement[c],
                number(&case["arrow_displacement"][c]),
                name,
            );
        }
        assert_eq!(
            arrow.visible,
            case["arrow_visible"].as_bool().unwrap(),
            "{name}"
        );
        let violations: Vec<f64> = case["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|record| number(&record["violation"]))
            .collect();
        let axis = violation_axis(&violations, case["tolerance"].as_f64()).unwrap();
        let threshold = match axis.scale {
            crate::AxisScale::SymmetricLog { linear_threshold } => Some(linear_threshold),
            _ => None,
        };
        assert_eq!(
            threshold.is_some(),
            case["symmetric_log"].as_bool().unwrap(),
            "{name}"
        );
        if let Some(threshold) = threshold {
            close(threshold, number(&case["threshold"]), name);
        }
        assert_eq!(
            axis.tolerance_line,
            case["tolerance_line"].as_bool().unwrap(),
            "{name}"
        );
    }
}
