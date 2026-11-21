//! Protects the public geometry description: it must equal the normalized description that the geometry
//! comparisons use, for every native region kind and for incomplete descriptions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::path::Path;

/// Read one reference vector of this crate.
///
/// Input: the file name in `tests/data/reference-vectors`. Output: the parsed JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Convert a JSON array of numbers to an owned vector.
fn floats(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

/// Convert a JSON array of number rows with the given shape to a matrix.
fn matrix(value: &Value, shape: (usize, usize)) -> Array2<f64> {
    let values: Vec<f64> = value
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| floats(row).to_vec())
        .collect();
    Array2::from_shape_vec(shape, values).unwrap()
}

/// Build a box from a JSON object with `lower` and `upper` lists.
fn design_box(value: &Value) -> DesignBox {
    DesignBox::new(floats(&value["lower"]), floats(&value["upper"])).unwrap()
}

/// Build the native region of one vector case: a bounding box, a planar or corner region with an explicit
/// envelope, or a hull fitted from inside rows with a classification tolerance.
fn case_region(inputs: &Value) -> Region {
    let bounds = design_box(&inputs["bounds"]);
    match inputs["region"].as_str().unwrap() {
        "bounding-box" => Region::BoundingBox(
            BoundingBoxRegion::from_box(bounds, design_box(&inputs["box"])).unwrap(),
        ),
        "planar" => {
            let cuts = inputs["cuts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|cut| {
                    PlanarCut::new(
                        floats(&cut["anchor"]),
                        floats(&cut["inward_normal"]),
                        floats(&cut["normalization"]),
                    )
                    .unwrap()
                })
                .collect();
            Region::Planar(
                PlanarRegion::from_box(bounds, design_box(&inputs["envelope"]), cuts).unwrap(),
            )
        }
        "corner" => {
            let cuts = inputs["cuts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|cut| {
                    let direction = cut["corner_direction"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|item| item.as_bool().unwrap())
                        .collect();
                    CornerCut::new(floats(&cut["anchor"]), direction).unwrap()
                })
                .collect();
            Region::CornerRemoval(
                CornerRemovalRegion::from_box(bounds, design_box(&inputs["envelope"]), cuts)
                    .unwrap(),
            )
        }
        "hull" => {
            let rows = inputs["inside_rows"].as_array().unwrap();
            let samples = matrix(&inputs["inside_rows"], (rows.len(), bounds.dimension()));
            let options = HullRegionOptions {
                classification_tolerance: inputs["classification_tolerance"].as_f64(),
                ..Default::default()
            };
            Region::ConvexHull(
                ConvexHullRegion::fit_with_options(
                    bounds,
                    samples.view(),
                    Array1::from_elem(rows.len(), true).view(),
                    &GeometryWorkPolicy::default(),
                    options,
                )
                .unwrap(),
            )
        }
        other => panic!("unknown region kind {other}"),
    }
}

/// Return the geometry status of a shared status name.
fn status(name: &str) -> GeometryStatus {
    match name {
        "work-limit" => GeometryStatus::WorkLimit,
        "arithmetic-unavailable" => GeometryStatus::ArithmeticUnavailable,
        "membership-tolerance" => GeometryStatus::MembershipTolerance,
        "hull-consistency" => GeometryStatus::HullConsistency,
        other => panic!("unknown status {other}"),
    }
}

/// Assert that an optional matrix equals the vector entry within absolute `1e-12`. The entry is a row list with
/// the shape `shape`, or `{"state": "unavailable"}` for None.
fn assert_matrix(
    actual: Option<&Array2<f64>>,
    expected: &Value,
    shape: (usize, usize),
    what: &str,
) {
    if expected.is_array() {
        let actual = actual.unwrap_or_else(|| panic!("{what} is missing"));
        assert_eq!(actual.dim(), shape, "{what}");
        let expected = matrix(expected, shape);
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() <= 1e-12),
            "{what}: {actual} differs from {expected}"
        );
    } else {
        assert_eq!(expected["state"], "unavailable", "{what}");
        assert!(actual.is_none(), "{what}: unexpected {actual:?}");
    }
}

/// `describe_geometry` returns the DesignOptPy descriptions of `G031-describe-geometry.json`, and the comparison of
/// two described regions agrees with their descriptions.
///
/// Seven cases: a fitted bounding box, a planar region without cuts, a planar triangle, an L-shaped corner region,
/// a hull with a positive classification tolerance (incomplete, `MembershipTolerance`), the triangle under
/// `maximum_combinations = 1` (incomplete, `WorkLimit`), and a planar region whose cut excludes the envelope
/// (complete, a `0 x 2` boundary, no bounds). Kind, completeness, and status compare exactly; arrays with absolute
/// tolerance `1e-12`. Rust uses `None` where the vector holds the status `"complete"`. The change from the uncut
/// box `[0.25, 0.75]^2` to the triangle is `0.25` within `1e-9`: the box enters as its four corners, and the corner
/// `(0.75, 0.75)` and each triangle vertex lie at infinity-norm distance `0.25` from the other set.
///
/// Regression: the public description must equal the comparison description.
#[test]
fn describe_geometry_matches_the_reference_descriptions() {
    let vector = reference_vector("G031-describe-geometry.json");
    let digits = u32::try_from(vector["precision_digits"].as_u64().unwrap()).unwrap();
    let mut regions = std::collections::HashMap::new();
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let region = case_region(&case["inputs"]);
        let policy = GeometryWorkPolicy {
            precision_digits: digits,
            maximum_combinations: case["policy"]
                .get("maximum_combinations")
                .map_or(GeometryWorkPolicy::default().maximum_combinations, |cap| {
                    Some(usize::try_from(cap.as_u64().unwrap()).unwrap())
                }),
            ..Default::default()
        };
        let description = describe_geometry(&region, &policy).unwrap();
        assert_eq!(description.kind.as_str(), case["kind"], "{name}");
        assert_eq!(description.complete, case["complete"], "{name}");
        let expected_status = case["status"].as_str().unwrap();
        assert_eq!(
            description.status,
            (expected_status != "complete").then(|| status(expected_status)),
            "{name}"
        );
        let shape = case["boundary_shape"].as_array().map(|shape| {
            let size = |index: usize| usize::try_from(shape[index].as_u64().unwrap()).unwrap();
            (size(0), size(1))
        });
        let dimension = region.bounds().dimension();
        assert_matrix(
            description.boundary.as_ref(),
            &case["boundary"],
            shape.unwrap_or((0, 0)),
            &format!("{name} boundary"),
        );
        assert_matrix(
            description.bounds.as_ref(),
            &case["bounds"],
            (2, dimension),
            &format!("{name} bounds"),
        );
        regions.insert(name.to_owned(), region);
    }
    let change = geometry_change(
        &regions["uncut-planar"],
        &regions["planar"],
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let expected = vector["change_uncut_planar_to_planar"].as_f64().unwrap();
    assert!((change - expected).abs() <= 1e-9, "change {change}");
}
