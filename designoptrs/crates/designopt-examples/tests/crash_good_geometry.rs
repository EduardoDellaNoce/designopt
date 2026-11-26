//! Protect both analytic crash-box branches, rejection of zero-area good-design sets, and the exact good share of a box,
//! also against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::DesignBox;
use designopt_examples::crash_measures;
use designopt_examples::crash_xray::{car_crash_good_geometry, good_area_fraction};
use ndarray::{Array1, Array2, array};

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return a JSON list of numbers as `f64` values.
fn floats(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Return true when `actual` equals `expected` within the relative tolerance `1e-12` (exactly for zero).
fn relatively_close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 1e-12 * expected.abs()
}

/// Check hand-computed triangle/quadrilateral boxes and every corner against crash performance requirements.
/// No inputs or return value. This regression protects both largest-box branches and zero-area rejection.
#[test]
fn analytic_crash_boxes_satisfy_energy_order_and_acceleration() {
    for (limit, lower, upper, vertices) in [
        (10.0, [0.0, 10.0], [10.0, 20.0], 5),
        (1.5, [1.5, 2.5], [2.5, 3.0], 4),
    ] {
        let result = car_crash_good_geometry([2.0, 1.0, 1.0, 2.0], limit).unwrap();
        assert_eq!(result.polygon.nrows(), vertices);
        for column in 0..2 {
            assert!((result.bounds.lower()[column] - lower[column]).abs() < 1e-12);
            assert!((result.bounds.upper()[column] - upper[column]).abs() < 1e-12);
        }
        let samples = Array2::from_shape_fn((4, 5), |(row, column)| match column {
            0 => {
                if row & 1 == 0 {
                    lower[0]
                } else {
                    upper[0]
                }
            }
            1 => {
                if row & 2 == 0 {
                    lower[1]
                } else {
                    upper[1]
                }
            }
            2 => 2.0,
            _ => 1.0,
        });
        let response = crash_measures(samples.view(), 2.0).unwrap();
        for row in response.performance_measure().rows() {
            assert!(row[0] <= 1e-12 && row[1] <= limit + 1e-12 && row[2] <= 1e-12);
        }
    }
    assert!(car_crash_good_geometry([2.0, 1.0, 1.0, 2.0], 1.0).is_err());
}

/// The exact good share of a box agrees with a fine grid of model labels, and the exact cases hold.
/// Regression: a clipping or area error in `good_area_fraction`, or a zero-area box reported as a number.
/// A straight border crosses at most `2*201` of the `201^2` grid cells, so each of the three borders
/// that cross the test box changes the grid share by at most `2/201`; the tolerance 0.03 covers all three.
#[test]
fn box_good_share_matches_the_crash_model() {
    let geometry = car_crash_good_geometry([2000.0, 0.3, 0.3, 15.6], 320.0).unwrap();
    // This box crosses the energy line, the acceleration limit F2 = 640000 N, and the order line F1 = F2.
    let candidate = DesignBox::new(array![3.0e5, 4.5e5], array![5.5e5, 6.6e5]).unwrap();
    let share = good_area_fraction(&geometry, &candidate).unwrap().unwrap();
    let cells = 201;
    let (lower, upper) = (candidate.lower(), candidate.upper());
    let centers = Array2::from_shape_fn((cells * cells, 5), |(row, column)| {
        let (i, j) = (row / cells, row % cells);
        match column {
            0 => lower[0] + (i as f64 + 0.5) * (upper[0] - lower[0]) / cells as f64,
            1 => lower[1] + (j as f64 + 0.5) * (upper[1] - lower[1]) / cells as f64,
            2 => 2000.0,
            _ => 0.3,
        }
    });
    let response = crash_measures(centers.view(), 15.6).unwrap();
    let good = response
        .performance_measure()
        .rows()
        .into_iter()
        .filter(|row| row[0] <= 0.0 && row[1] <= 320.0 && row[2] <= 0.0)
        .count();
    let grid_share = good as f64 / (cells * cells) as f64;
    assert!(0.0 < share && share < 1.0);
    assert!((share - grid_share).abs() < 0.03, "{share} vs {grid_share}");
    // The largest good box lies inside the polygon, a box below the energy line holds no good design,
    // and a box with a zero-width side has no area, so its share is unavailable.
    let inside = good_area_fraction(&geometry, &geometry.bounds)
        .unwrap()
        .unwrap();
    assert!((inside - 1.0).abs() < 1e-12);
    let below = DesignBox::new(array![1e5, 1e5], array![2e5, 2e5]).unwrap();
    assert_eq!(good_area_fraction(&geometry, &below).unwrap(), Some(0.0));
    let flat = DesignBox::new(array![4e5, 6e5], array![5e5, 6e5]).unwrap();
    assert_eq!(good_area_fraction(&geometry, &flat).unwrap(), None);
}

/// The analytic geometry and the exact good share agree with the reviewed DesignOptPy values.
///
/// Fixture: `G232-good-area-fraction.json`, seven cases of `car_crash_good_geometry` and `good_area_fraction`
/// (largest box, half square, a box across the order and energy lines, a disjoint box, a box without area, the whole
/// triangle, and a quadrilateral good region). Tolerances: the polygon vertices and the largest-box bounds within
/// `1e-12` relative (the forces are about `1e5` to `1e6` N); the share within `1e-12` absolute; a `null` share must
/// stay `None`; the polygon row counts compare exactly.
///
/// Regression: a Rust share or geometry that differs from the reviewed DesignOptPy share.
#[test]
fn good_area_fraction_matches_the_reference_vectors() {
    let vectors = reference_vector("G232-good-area-fraction.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let parameters: [f64; 4] = floats(&case["system_parameters"]).try_into().unwrap();
        let limit = case["maximum_acceleration"].as_f64().unwrap();
        let geometry = car_crash_good_geometry(parameters, limit).unwrap();
        let polygon = case["polygon"].as_array().unwrap();
        assert_eq!(
            geometry.polygon.nrows(),
            polygon.len(),
            "{name}: polygon rows"
        );
        for (row, expected) in geometry.polygon.rows().into_iter().zip(polygon) {
            for (actual, expected) in row.iter().zip(floats(expected)) {
                assert!(
                    relatively_close(*actual, expected),
                    "{name}: polygon {actual} vs {expected}"
                );
            }
        }
        let largest = case["largest_box"].as_array().unwrap();
        for (bounds, expected) in [geometry.bounds.lower(), geometry.bounds.upper()]
            .into_iter()
            .zip(largest)
        {
            for (actual, expected) in bounds.iter().zip(floats(expected)) {
                assert!(
                    relatively_close(*actual, expected),
                    "{name}: largest box {actual} vs {expected}"
                );
            }
        }
        let candidate = DesignBox::new(
            Array1::from(floats(&case["box"]["lower"])),
            Array1::from(floats(&case["box"]["upper"])),
        )
        .unwrap();
        let share = good_area_fraction(&geometry, &candidate).unwrap();
        let expected = &case["good_area_fraction"];
        match expected.as_f64() {
            Some(expected) => {
                let actual = share.unwrap_or_else(|| panic!("{name}: share unavailable"));
                assert!(
                    (actual - expected).abs() <= 1e-12,
                    "{name}: share {actual} vs {expected}"
                );
            }
            None => {
                assert!(expected.is_null(), "{name}: share must be a number or null");
                assert_eq!(share, None, "{name}: share must stay unavailable");
            }
        }
    }
}
