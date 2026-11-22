//! Protect the axis-scale decisions of the constraint and objective progress views against the
//! DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::constraint::{history_axis, objective_scale, violation_axis};
use super::objective::objective_scales;
use crate::HistoryRenderer;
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

/// Decode a list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Assert relative agreement within `1e-12`.
fn close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs(),
        "{what}: {actual} versus {expected}"
    );
}

/// Every case of `G128-progress-axis-scales.json` gives the recorded objective-axis scale of the
/// design view or of the history-only view, the off-scale start flag, the violation-axis scale, its
/// threshold and upper limit, and the tolerance-line flag; every case of
/// `G130-objective-axis-scales.json` gives the recorded horizontal and vertical scales of the
/// objective panel for each renderer.
///
/// Fixture: the cases of the two files. Scales and flags compare exactly (by their Matplotlib
/// names), numbers with relative tolerance `1e-12`. The SVG holds screen coordinates only, so this
/// test reads the private rules that the views use.
/// Regression: a scale decision that differs from DesignOptPy, for example a logarithmic axis for a
/// nonpositive start, a symmetric logarithmic axis with another threshold or limit, or a renderer
/// that gets another axis scale.
#[test]
fn progress_axis_scales_match_reference_vectors() {
    let file = vectors("G128-progress-axis-scales.json");
    for case in file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let objective = numbers(&case["objective"]);
        if case["dimension"].as_u64() == Some(2) {
            assert_eq!(
                objective_scale(&objective).as_str(),
                case["objective_scale"].as_str().unwrap(),
                "{name}"
            );
        } else {
            let axis = history_axis(&objective[1..], objective[0]);
            assert_eq!(
                axis.scale.as_str(),
                case["history_objective_scale"].as_str().unwrap(),
                "{name}"
            );
            assert_eq!(
                axis.off_scale,
                case["off_scale_start"].as_bool().unwrap(),
                "{name}"
            );
        }
        let violations: Vec<f64> = case["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|record| number(&record["violation"]))
            .collect();
        let axis = violation_axis(&violations, case["tolerance"].as_f64()).unwrap();
        assert_eq!(
            axis.scale.as_str(),
            case["violation_scale"].as_str().unwrap(),
            "{name}"
        );
        if let crate::AxisScale::SymmetricLog { linear_threshold } = axis.scale {
            close(linear_threshold, number(&case["threshold"]), name);
        } else {
            assert!(case["threshold"].is_null(), "{name}");
        }
        close(axis.top, number(&case["violation_top"]), name);
        assert_eq!(
            axis.tolerance_line,
            case["tolerance_line"].as_bool().unwrap(),
            "{name}"
        );
    }
    let file = vectors("G130-objective-axis-scales.json");
    for case in file["cases"].as_array().unwrap() {
        let renderer = HistoryRenderer::from_name(case["line_type"].as_str().unwrap()).unwrap();
        let (x, y) = objective_scales(renderer, &numbers(&case["objective"]));
        assert_eq!(x.as_str(), case["x_scale"].as_str().unwrap(), "{case}");
        assert_eq!(y.as_str(), case["y_scale"].as_str().unwrap(), "{case}");
    }
}
