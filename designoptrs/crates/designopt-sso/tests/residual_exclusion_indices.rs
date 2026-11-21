//! Protect the rows of the requested exclusions that remain inside a trimmed box or region product.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentTrimmingOptions, initialize_component_regions,
    trim_components,
};
use designopt_sso::{TrimOptions, TrimmingPasses, trim_box, trimming_bounding_box};
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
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

/// Return whether `actual` equals `expected` within relative `1e-12` (absolute for a zero target).
fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0)
}

/// `trim_box` reports the rows of the requested exclusions inside the selected box, as DesignOptPy does: the worked
/// one-dimensional case, where row 2 shares the coordinate of a viable row and stays inside; a two-dimensional case
/// where every exclusion leaves; and an empty order. Tolerance: indices, counts, and flags exact; box and measure
/// relative `1e-12`. A `start_box` tagged unavailable means the strict bounding box of all rows.
///
/// Regression: callers cannot find which rejected rows remain inside the trimmed box.
#[test]
fn trim_box_residual_indices_match_the_python_reference_vectors() -> Result<()> {
    let vector = reference_vector("G004-residual-exclusion-indices.json");
    let cases = vector["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let rows: Vec<Vec<f64>> = case["samples"]
            .as_array()
            .expect("rows")
            .iter()
            .map(numbers)
            .collect();
        let samples = Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j]);
        let viable = Array1::from_iter(
            case["viable"]
                .as_array()
                .expect("viable")
                .iter()
                .map(|value| value.as_bool().expect("flag")),
        );
        let order = indices(&case["order"]);
        let start = if case["start_box"].get("state").is_some() {
            trimming_bounding_box(samples.view())?
        } else {
            DesignBox::new(
                Array1::from(numbers(&case["start_box"]["lower"])),
                Array1::from(numbers(&case["start_box"]["upper"])),
            )?
        };
        let options = TrimOptions {
            slack: case["slack"].as_f64().expect("slack"),
            passes: TrimmingPasses::from_name(case["passes"].as_str().expect("passes"))
                .expect("known passes"),
            ..TrimOptions::default()
        };
        // The vector stores one order per case; the Rust search takes a list of orders.
        let result = trim_box(samples.view(), viable.view(), &[order], &start, &options)?;
        let expected = &case["candidate_box"];
        for (values, key) in [
            (result.candidate_box.lower(), "lower"),
            (result.candidate_box.upper(), "upper"),
        ] {
            let wanted = numbers(&expected[key]);
            assert!(
                values.iter().zip(&wanted).all(|(a, b)| close(*a, *b)),
                "{name} {key}: {values} != {wanted:?}"
            );
        }
        let measure = case["measure"].as_f64().expect("measure");
        assert!(close(result.measure, measure), "{name}: {}", result.measure);
        assert_eq!(
            result.residual_exclusion_indices,
            indices(&case["residual_exclusion_indices"]),
            "{name}"
        );
        assert_eq!(
            result.residual_exclusions,
            case["residual_exclusions"].as_u64().expect("count") as usize,
            "{name}"
        );
        assert_eq!(
            result.all_requested_exclusions_removed(),
            case["all_requested_exclusions_removed"]
                .as_bool()
                .expect("flag"),
            "{name}"
        );
    }
    Ok(())
}

/// A component trim reports the rows inside the selected product that are not acceptable, and their count agrees.
///
/// Two one-variable planar components cover `[0, 1]^2` and hold the rows `(0.2, 0.5)`, `(0.8, 0.5)`, `(0.5, 0.5)`,
/// `(0.5, 0.5)`, and `(0.9, 0.9)`. Rows 2 and 4 are rejected. Row 2 lies between the viable rows 0 and 1 in the first
/// coordinate, shares the second coordinate with them, and coincides with viable row 3. Membership includes the
/// boundary, so no cut can exclude row 2 and keep row 3, and row 2 stays inside. Row 4 can leave. The fixture is the
/// one of the DesignOptPy test of the same name, with single passes.
/// Regression: the component trim reports a count without the rows, or rows that disagree with the count.
#[test]
fn component_residual_indices_match_the_count() -> Result<()> {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &domain,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let samples = array![[0.2, 0.5], [0.8, 0.5], [0.5, 0.5], [0.5, 0.5], [0.9, 0.9]];
    let acceptable = array![true, true, false, true, false];
    let useful = array![true, true, true, true, true];
    let scores = array![-1.0, -1.0, 1.0, -1.0, 1.0];
    let result = trim_components(
        &regions,
        &layout,
        samples.view(),
        acceptable.view(),
        useful.view(),
        scores.view(),
        &ComponentTrimmingOptions {
            passes: TrimmingPasses::Single,
            ..ComponentTrimmingOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(0),
    )?;
    let expected: Vec<usize> = (0..samples.nrows())
        .filter(|&row| result.is_inside[row] && !acceptable[row])
        .collect();
    assert_eq!(result.residual_exclusion_indices, expected);
    assert_eq!(
        result.residual_exclusion_indices.len(),
        result.residual_exclusions
    );
    assert_eq!(result.residual_exclusion_indices, vec![2]);
    assert!(!result.all_requested_exclusions_removed());
    Ok(())
}
