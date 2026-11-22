//! Protect the load-arrow, wall-extent, design-fill, and line-width rules of the truss structure
//! figure against drift from DesignOptPy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{fill_designs, largest_span, line_widths, load_arrows, wall_extent};
use ndarray::Array2;
use serde_json::Value;
use std::path::Path;

/// Read one file of `tests/data/reference-vectors` as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Decode one number: a JSON number or the NaN tag `{"state": "nonfinite", "value": "nan"}`.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    assert_eq!(value["value"], "nan", "unknown nonfinite value {value}");
    f64::NAN
}

/// Decode a JSON list of equally long rows of numbers; `columns` fixes the width of empty rows.
fn matrix(value: &Value, columns: Option<usize>) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value
        .as_array()
        .expect("list of rows")
        .iter()
        .map(|row| row.as_array().expect("row").iter().map(number).collect())
        .collect();
    let width = columns.unwrap_or_else(|| rows.first().map_or(0, Vec::len));
    Array2::from_shape_vec((rows.len(), width), rows.into_iter().flatten().collect())
        .expect("rectangular matrix")
}

/// Decode a JSON list of zero-based member endpoint pairs.
fn members(value: &Value) -> Vec<[usize; 2]> {
    value
        .as_array()
        .expect("member list")
        .iter()
        .map(|pair| {
            let index =
                |k: usize| usize::try_from(pair[k].as_u64().expect("index")).expect("usize");
            [index(0), index(1)]
        })
        .collect()
}

/// The load arrows follow the DesignOptPy rules: one common scale, the pull rule along a bar,
/// and overflow-safe norms.
///
/// Fixture: `G284-load-arrows.json`: the 4-bar initial geometry with its load along the bar to
/// node 2 (pull), a two-bar truss with an inclined load along the bar to node 0 (pull), the 12-bar
/// tip load with `load_length` 0.3 in 3D (push), and the first case with loads times `1e200`.
/// Tolerance: starts and ends within absolute `1e-12` times the largest coordinate span; loaded
/// nodes and pull flags exact. Regression: arrows that hide behind a bar, lose the load ratios, or
/// overflow for huge loads.
#[test]
fn load_arrows_match_reference_vectors() {
    let vectors = reference_vector("G284-load-arrows.json");
    for case in vectors["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let positions = matrix(&case["positions"], None);
        let forces = matrix(&case["forces"], None);
        let length = case["load_length"].as_f64();
        let three_dimensional = case["three_dimensional"].as_bool().expect("flag");
        let arrows = load_arrows(
            positions.view(),
            forces.view(),
            &members(&case["connectivity"]),
            length,
            three_dimensional,
        )
        .unwrap();
        let loaded: Vec<usize> = case["loaded"]
            .as_array()
            .expect("loaded")
            .iter()
            .map(|v| usize::try_from(v.as_u64().expect("index")).expect("usize"))
            .collect();
        let pulls: Vec<bool> = case["pulls"]
            .as_array()
            .expect("pulls")
            .iter()
            .map(|v| v.as_bool().expect("flag"))
            .collect();
        assert_eq!(arrows.loaded, loaded, "{name}: loaded nodes");
        assert_eq!(arrows.pulls, pulls, "{name}: pulls");
        let tolerance = 1e-12 * largest_span(positions.view());
        for (actual, key) in [(&arrows.starts, "starts"), (&arrows.ends, "ends")] {
            let expected = matrix(&case[key], Some(positions.ncols()));
            assert_eq!(actual.dim(), expected.dim(), "{name}: {key} shape");
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert!((a - e).abs() <= tolerance, "{name}: {key} {a} against {e}");
            }
        }
    }
}

/// The wall covers the supported nodes plus a margin and never collapses to a point.
///
/// Fixture: `G284-wall-extent.json`: a two-bar 2D truss, the 12-bar initial geometry in 3D, one
/// covered node with a zero range, and the first case with margin fraction 0. Tolerance: absolute
/// `1e-12`. Regression: walls that miss the supports, collapse, or get a margin from a zero
/// fraction.
#[test]
fn wall_extent_matches_reference_vectors() {
    let vectors = reference_vector("G284-wall-extent.json");
    for case in vectors["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let positions = matrix(&case["positions"], None);
        let supported: Vec<bool> = case["supported"]
            .as_array()
            .expect("mask")
            .iter()
            .map(|v| v.as_bool().expect("flag"))
            .collect();
        let extent = wall_extent(
            positions.view(),
            Some(&supported),
            case["margin_fraction"].as_f64(),
        )
        .unwrap();
        let expected = matrix(&case["extent"], Some(2));
        assert_eq!(extent.len(), expected.nrows(), "{name}: axis count");
        for (bounds, target) in extent.iter().zip(expected.rows()) {
            for (a, e) in bounds.iter().zip(target.iter()) {
                assert!((a - e).abs() <= 1e-12, "{name}: {a} against {e}");
            }
        }
    }
}

/// The private fill of the figure equals the DesignOptPy fill of movable node coordinates.
///
/// Fixture: `G284-movable-node-positions.json` (the file of the truss crate test): partial and full
/// NaN rows, the 12-bar spatial truss, and a base without NaN with two empty designs. Tolerance:
/// exact. Regression: a figure that draws another geometry than the model evaluates.
#[test]
fn design_fill_matches_reference_vectors() {
    let vectors = reference_vector("G284-movable-node-positions.json");
    for case in vectors["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let base = matrix(&case["node_positions"], None);
        let columns =
            usize::try_from(case["design_columns"].as_u64().expect("count")).expect("usize count");
        let designs = matrix(&case["designs"], Some(columns));
        let filled = fill_designs(base.view(), designs.view());
        let expected = case["expected"].as_array().expect("geometries");
        assert_eq!(filled.shape()[0], expected.len(), "{name}: sample count");
        for (geometry, target) in filled.outer_iter().zip(expected) {
            let target = matrix(target, Some(base.ncols()));
            assert_eq!(geometry.dim(), target.dim(), "{name}: shape");
            assert!(
                geometry.iter().zip(target.iter()).all(|(a, b)| a == b),
                "{name}: {geometry} against {target}"
            );
        }
    }
}

/// Line widths follow the DesignOptPy area rule, without the display floor of the diagnostic figure.
///
/// Fixture, maximum 3 pixels: areas `[1, 3]` with the origin rule give `[1, 3]` (a 1.5-pixel floor
/// would give `[1.5, 3]`); areas `[1, 3]` with a 2-pixel minimum give `[2, 3]`; equal areas `[2, 2]`
/// give `[3, 3]`; no areas give the maximum. Tolerance: absolute `1e-12`. Regression: widths
/// that drift from the DesignOptPy rule.
#[test]
fn line_widths_follow_area_rule() {
    let close = |actual: Vec<f64>, expected: [f64; 2]| {
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, e)| (a - e).abs() <= 1e-12),
            "{actual:?} against {expected:?}"
        );
    };
    close(line_widths(Some(&[1.0, 3.0]), 2, None, 3.0), [1.0, 3.0]);
    close(
        line_widths(Some(&[1.0, 3.0]), 2, Some(2.0), 3.0),
        [2.0, 3.0],
    );
    close(line_widths(Some(&[2.0, 2.0]), 2, None, 3.0), [3.0, 3.0]);
    close(line_widths(None, 2, Some(2.0), 3.0), [3.0, 3.0]);
}
