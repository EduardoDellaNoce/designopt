//! The planar and corner trimming proposals of the `trimming_proposals` lesson of `designopt-examples`
//! equal those of DesignOptPy.

use designopt_regions::*;
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::path::Path;

/// Absolute tolerance of anchors, inward normals, and normalizations.
const TOLERANCE: f64 = 1e-12;

/// Read and parse one JSON file of `tests/data/reference-vectors`.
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
#[test]
fn lesson_proposals_match_the_reference_vectors() {
    // Each case adds the unit-domain corners 0 and 1 to the five lesson rows, so the sample bounds are the unit domain.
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
