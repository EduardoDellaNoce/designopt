//! Protects the planar and corner trimming proposals of the fixed rows of the `trimming_proposals` lesson of
//! `designopt-examples`, with the unit domain as the sample bounds: their count, order, geometry, and removal masks
//! equal those of DesignOptPy.

use designopt_regions::*;
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::path::Path;

/// Absolute tolerance of anchors, inward normals, and normalizations.
const TOLERANCE: f64 = 1e-12;

/// Read one reference vector of this crate.
///
/// Input: the file name in `tests/data/reference-vectors`. Output: the parsed JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Convert a JSON array of numbers to a vector of `f64`.
fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

/// Convert a JSON array of Booleans to a vector of `bool`.
fn booleans(value: &Value) -> Vec<bool> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_bool().unwrap())
        .collect()
}

/// Assert that `actual` agrees with `expected` within [`TOLERANCE`] absolute in every entry.
///
/// Inputs: the native vector, the expected values, and a description for the failure message.
fn assert_close(actual: &Array1<f64>, expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "length of {what}");
    for (value, wanted) in actual.iter().zip(expected) {
        assert!(
            (value - wanted).abs() <= TOLERANCE,
            "{what}: {value} differs from {wanted}"
        );
    }
}

/// The proposals of the lesson fixture equal the DesignOptPy proposals, in order.
///
/// The vector `G018-trimming-proposals.json` holds three cases: planar trimming (normalized, slack 0.5), corner
/// removal in two coordinates (not normalized, slack 1), and corner removal in three coordinates (not normalized,
/// slack 0.5). Each case has the five fixed rows of the lesson, then the unit-domain corners 0 and 1, so the sample
/// bounds equal the unit domain. Target row 0; preferred keep rows 1 to 4. Each case calls the proposal function
/// with the recorded options. Tolerance: anchors, inward normals, and normalizations within `1e-12` absolute;
/// proposal counts, proposal order, corner directions, and removal masks exactly.
///
/// Regression: Rust proposals that differ from the DesignOptPy proposals that the lesson teaches, or that come in
/// another order, so the lesson panels of both languages would show other cuts.
#[test]
fn lesson_proposals_match_the_reference_vectors() {
    let vector = reference_vector("G018-trimming-proposals.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let rows: Vec<Vec<f64>> = case["samples"]
            .as_array()
            .unwrap()
            .iter()
            .map(floats)
            .collect();
        let samples = Array2::from_shape_vec(
            (rows.len(), rows[0].len()),
            rows.into_iter().flatten().collect(),
        )
        .unwrap();
        let keep = Array1::from_vec(booleans(&case["is_keep"]));
        let target = usize::try_from(case["target"].as_u64().unwrap()).unwrap();
        let options = &case["options"];
        let slack = options["trimming_slack"].as_f64().unwrap();
        let consider_only_keep_in_slack = options["consider_only_keep_in_slack"].as_bool().unwrap();
        let normalize_variables = options["normalize_variables"].as_bool().unwrap();
        let proposals = if name == "planar" {
            assert_eq!(options["reference_designs"].as_str(), Some("keep"));
            planar_trimming_candidates(
                samples.view(),
                target,
                keep.view(),
                &PlanarTrimmingOptions {
                    reference_designs: ReferenceDesigns::Keep,
                    trimming_slack: slack,
                    consider_only_keep_in_slack,
                    normalize_variables,
                    ..Default::default()
                },
            )
        } else {
            assert_eq!(options["corners_to_test"].as_str(), Some("all"));
            corner_removal_candidates(
                samples.view(),
                target,
                keep.view(),
                &CornerTrimmingOptions {
                    corners_to_test: CornerSearch::All,
                    trimming_slack: slack,
                    consider_only_keep_in_slack,
                    normalize_variables,
                    ..Default::default()
                },
            )
        }
        .unwrap();
        let expected = case["proposals"].as_array().unwrap();
        assert_eq!(proposals.len(), expected.len(), "proposal count of {name}");
        for (k, (proposal, reference)) in proposals.iter().zip(expected).enumerate() {
            assert_eq!(
                proposal.removal.to_vec(),
                booleans(&reference["removal"]),
                "removal mask of {name} proposal {k}"
            );
            match &proposal.cut {
                RegionCut::Planar(cut) => {
                    assert_eq!(name, "planar", "{name} proposal {k} is a planar cut");
                    assert_close(
                        cut.anchor(),
                        &floats(&reference["anchor"]),
                        &format!("anchor of {name} proposal {k}"),
                    );
                    assert_close(
                        cut.inward_normal(),
                        &floats(&reference["inward_normal"]),
                        &format!("inward normal of {name} proposal {k}"),
                    );
                    assert_close(
                        cut.normalization(),
                        &floats(&reference["normalization"]),
                        &format!("normalization of {name} proposal {k}"),
                    );
                }
                RegionCut::Corner(cut) => {
                    assert_ne!(name, "planar", "{name} proposal {k} is a corner cut");
                    assert_eq!(
                        cut.direction().to_vec(),
                        booleans(&reference["corner_direction"]),
                        "corner direction of {name} proposal {k}"
                    );
                    assert_close(
                        cut.anchor(),
                        &floats(&reference["anchor"]),
                        &format!("anchor of {name} proposal {k}"),
                    );
                }
                RegionCut::Dynamic(_) => panic!("{name} proposal {k} is a dynamic cut"),
            }
        }
    }
}
