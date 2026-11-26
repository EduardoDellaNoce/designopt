//! Behavior regressions for the boundary-band selection of a local refit: `select_boundary_band` reproduces
//! the DesignOptPy reference vectors and rejects nonfinite deficits and invalid options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_surrogate::{BoundaryBandOptions, select_boundary_band};
use ndarray::{Array2, array};
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Read a JSON array of numbers.
fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

/// Check `actual` against `expected` with the relative tolerance `1e-15`.
fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-15 * expected.abs(),
        "{what}: {actual} differs from the reference {expected}"
    );
}

/// Every case of `G207-boundary-band-selection.json` (cases A to F: an inclusive band, a widened selection, a
/// tie that keeps the row order, fewer rows than the minimum, the largest deficit of each row, and zero rows)
/// gives the reference masks, counts, and flags exactly, and the reference absolute deficits and largest
/// deficit within the relative tolerance `1e-15`. Each deficit matrix has the shape of `deficits_shape`, so
/// case F keeps its one column. An unavailable largest deficit is `None`.
///
/// Regression: an exclusive band, a widening that ignores the minimum, an unstable tie order, a multi-column
/// rule other than the largest deficit, or a zero instead of `None` for an empty selection.
#[test]
fn boundary_band_selection_matches_the_reference_vectors() {
    let file = reference("G207-boundary-band-selection.json");
    let cases = file["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let shape = numbers(&case["deficits_shape"]);
        let (rows, columns) = (shape[0] as usize, shape[1] as usize);
        let values: Vec<f64> = case["deficits"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(numbers)
            .collect();
        let deficits = Array2::from_shape_vec((rows, columns), values).unwrap();
        let options = BoundaryBandOptions {
            band: case["band"].as_f64().unwrap(),
            minimum_count: case["minimum_count"].as_u64().unwrap() as usize,
        };
        let selection = select_boundary_band(deficits.view(), &options).unwrap();
        let expected_mask: Vec<bool> = case["is_selected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_bool().unwrap())
            .collect();
        assert_eq!(selection.is_selected.to_vec(), expected_mask, "{name}");
        assert_eq!(
            selection.design_count,
            case["design_count"].as_u64().unwrap() as usize,
            "{name}"
        );
        assert_eq!(
            selection.is_widened,
            case["is_widened"].as_bool().unwrap(),
            "{name}"
        );
        assert_eq!(
            (selection.band, selection.minimum_count),
            (options.band, options.minimum_count)
        );
        let expected_absolute = numbers(&case["absolute_deficit"]);
        assert_eq!(
            selection.absolute_deficit.len(),
            expected_absolute.len(),
            "{name}"
        );
        for (actual, expected) in selection.absolute_deficit.iter().zip(&expected_absolute) {
            assert_close(*actual, *expected, name);
        }
        match case["largest_deficit"].as_f64() {
            Some(expected) => assert_close(selection.largest_deficit.unwrap(), expected, name),
            None => {
                assert_eq!(case["largest_deficit"]["state"], "unavailable", "{name}");
                assert_eq!(selection.largest_deficit, None, "{name}");
            }
        }
    }
}

/// NaN and infinite deficits, zero requirement columns, a zero or infinite band, and a zero minimum count are
/// input errors with the DesignOptPy texts. The options are checked before the deficits, so an invalid band
/// with nonfinite deficits reports the band.
///
/// Regression: silent ranking of nonfinite values or acceptance of an invalid control.
#[test]
fn boundary_band_selection_rejects_nonfinite_deficits_and_invalid_options() {
    let defaults = BoundaryBandOptions::default();
    let message = |deficits: Array2<f64>, options: &BoundaryBandOptions| match select_boundary_band(
        deficits.view(),
        options,
    ) {
        Err(DesignOptError::InvalidInput(message)) => message,
        other => panic!("expected an input error, got {other:?}"),
    };
    assert_eq!(
        message(array![[f64::NAN]], &defaults),
        "deficits must be finite"
    );
    assert_eq!(
        message(array![[f64::INFINITY]], &defaults),
        "deficits must be finite"
    );
    assert_eq!(
        message(Array2::zeros((2, 0)), &defaults),
        "deficits must have at least one requirement column"
    );
    for band in [0.0, f64::INFINITY, f64::NAN, -0.1] {
        let options = BoundaryBandOptions {
            band,
            ..defaults.clone()
        };
        assert_eq!(
            message(array![[f64::NAN]], &options),
            "band must be positive and finite"
        );
    }
    let options = BoundaryBandOptions {
        minimum_count: 0,
        ..defaults
    };
    assert_eq!(
        message(array![[0.0]], &options),
        "minimum_count must be a positive integer; received 0"
    );
}
