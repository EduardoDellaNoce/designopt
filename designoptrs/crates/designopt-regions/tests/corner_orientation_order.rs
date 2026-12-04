//! Protects the proposal order of complete corner searches, which decides exact ties in component trimming.

use designopt_regions::*;
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::path::Path;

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

/// Compare proposals with the expected vector proposals in order: masks exactly, anchors within `1e-12` absolute.
fn assert_proposals_match(proposals: &[TrimmingProposal], expected: &Value) {
    let expected = expected.as_array().unwrap();
    assert_eq!(proposals.len(), expected.len());
    for (k, (proposal, reference)) in proposals.iter().zip(expected).enumerate() {
        let RegionCut::Corner(cut) = &proposal.cut else {
            panic!("proposal {k} is not a corner cut");
        };
        assert_eq!(
            cut.direction().to_vec(),
            booleans(&reference["orientation"]),
            "orientation of proposal {k}"
        );
        assert_eq!(
            proposal.removal.to_vec(),
            booleans(&reference["removal"]),
            "removal mask of proposal {k}"
        );
        for (value, wanted) in cut.anchor().iter().zip(floats(&reference["anchor"])) {
            assert!(
                (value - wanted).abs() <= 1e-12,
                "anchor of proposal {k}: {value} differs from {wanted}"
            );
        }
    }
}

/// Complete corner searches return the proposals in the DesignOptPy order, last coordinate fastest.
#[test]
fn corner_proposals_follow_the_reference_orientation_order() {
    // DesignOptPy `corner_removal_candidates` with the default options made this vector.
    let vector = reference_vector("G324-corner-orientation-order.json");
    let rows: Vec<Vec<f64>> = vector["samples"]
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
    let keep = Array1::from_vec(booleans(&vector["keep"]));
    let target = usize::try_from(vector["target"].as_u64().unwrap()).unwrap();

    let all = corner_removal_candidates(
        samples.view(),
        target,
        keep.view(),
        &CornerTrimmingOptions::default(),
    )
    .unwrap();
    assert_proposals_match(&all, &vector["all"]);

    let away = corner_removal_candidates(
        samples.view(),
        target,
        keep.view(),
        &CornerTrimmingOptions {
            corners_to_test: CornerSearch::Away,
            ..Default::default()
        },
    )
    .unwrap();
    assert_proposals_match(&away, &vector["away"]);
}
