//! Protects `sampling_box_slack` of bounding-box and hull regions: it widens proposals and leaves membership alone.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2, array};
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

/// Convert a JSON box record `{lower, upper}` to a `DesignBox`.
fn design_box(value: &Value) -> DesignBox {
    DesignBox::new(floats(&value["lower"]), floats(&value["upper"])).unwrap()
}

/// Fit the bounding box of the fixture with the given slack.
fn box_region(
    domain: &DesignBox,
    samples: &Array2<f64>,
    inside: &Array1<bool>,
    slack: f64,
) -> RegionResult<BoundingBoxRegion> {
    BoundingBoxRegion::fit(domain.clone(), samples.view(), inside.view())?.with_options(
        BoxRegionOptions {
            sampling_box_slack: slack,
            ..Default::default()
        },
    )
}

/// Fit the hull of the fixture with the given slack.
fn hull_region(
    domain: &DesignBox,
    samples: &Array2<f64>,
    inside: &Array1<bool>,
    slack: f64,
) -> RegionResult<ConvexHullRegion> {
    ConvexHullRegion::fit_with_options(
        domain.clone(),
        samples.view(),
        inside.view(),
        &GeometryWorkPolicy::default(),
        HullRegionOptions {
            sampling_box_slack: slack,
            ..Default::default()
        },
    )
}

/// Bit patterns of the endpoints of a box, for exact comparisons.
fn bits(bounds: &DesignBox) -> Vec<u64> {
    bounds
        .lower()
        .iter()
        .chain(bounds.upper())
        .map(|value| value.to_bits())
        .collect()
}

/// The proposal box moves from the fitted box toward the relaxed evidence box as the slack grows,
/// zero slack keeps the former box bit for bit, invalid slack is refused, and membership never changes.
///
/// The vector `G027-sampling-box-slack.json` comes from DesignOptPy `BoundingBoxRegion.fit` and
/// `ConvexHullRegion.fit`. Endpoints are compared within `1e-12` times the domain width.
///
/// Regression: Rust box and hull regions had no slack, so their proposals could not cover the relaxed evidence
/// that DesignOptPy samples; the option must change proposals only.
#[test]
fn sampling_box_slack_interpolates_toward_the_relaxed_evidence_box() {
    let vector = reference_vector("G027-sampling-box-slack.json");
    let domain = design_box(&vector["domain"]);
    let rows: Vec<Array1<f64>> = vector["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(floats)
        .collect();
    let samples = Array2::from_shape_fn((rows.len(), 2), |(i, j)| rows[i][j]);
    let inside: Array1<bool> = vector["inside"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_bool().unwrap())
        .collect();
    let tolerance = 1e-12 * 10.0;

    for case in vector["cases"].as_array().unwrap() {
        let slack = case["sampling_box_slack"].as_f64().unwrap();
        let expected = design_box(&case["sampling_box"]);
        let region = match case["region"].as_str().unwrap() {
            "box" => Region::BoundingBox(box_region(&domain, &samples, &inside, slack).unwrap()),
            "hull" => Region::ConvexHull(hull_region(&domain, &samples, &inside, slack).unwrap()),
            other => panic!("unknown region kind {other}"),
        };
        let actual = region.sampling_box();
        for (value, wanted) in actual
            .lower()
            .iter()
            .chain(actual.upper())
            .zip(expected.lower().iter().chain(expected.upper()))
        {
            assert!(
                (value - wanted).abs() <= tolerance,
                "{} slack {slack}: endpoint {value} differs from {wanted}",
                case["region"]
            );
        }
    }

    // Zero slack keeps the former proposal box exactly: the fitted box and the hull evidence box.
    let plain_box = BoundingBoxRegion::fit(domain.clone(), samples.view(), inside.view()).unwrap();
    let plain_hull = ConvexHullRegion::fit(
        domain.clone(),
        samples.view(),
        inside.view(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let zero_box = box_region(&domain, &samples, &inside, 0.0).unwrap();
    let zero_hull = hull_region(&domain, &samples, &inside, 0.0).unwrap();
    assert_eq!(
        bits(zero_box.sampling_box()),
        bits(plain_box.sampling_box())
    );
    assert_eq!(
        bits(zero_hull.sampling_box()),
        bits(plain_hull.sampling_box())
    );

    // Slack changes proposals, not membership or the display envelope.
    // (7, 4) lies outside both fitted regions and inside the slack-one proposal box.
    let probes = array![[7.0, 4.0], [3.0, 3.0], [2.5, 2.5]];
    let wide_box = box_region(&domain, &samples, &inside, 1.0).unwrap();
    let wide_hull = hull_region(&domain, &samples, &inside, 1.0).unwrap();
    assert!(wide_box.sampling_box().contains(probes.view()).unwrap()[0]);
    assert_eq!(
        wide_box.classify(probes.view()).unwrap().is_inside,
        plain_box.classify(probes.view()).unwrap().is_inside
    );
    assert_eq!(
        wide_hull.classify(probes.view()).unwrap().is_inside,
        plain_hull.classify(probes.view()).unwrap().is_inside
    );
    assert_eq!(
        bits(wide_box.plot_envelope()),
        bits(plain_box.plot_envelope())
    );
    assert_eq!(
        bits(wide_hull.plot_envelope()),
        bits(plain_hull.plot_envelope())
    );

    // A slack outside [0, 1] or NaN is refused before any work.
    for slack in [1.5, -0.1, f64::NAN] {
        assert!(matches!(
            box_region(&domain, &samples, &inside, slack),
            Err(RegionError::InvalidInput(_))
        ));
        assert!(matches!(
            hull_region(&domain, &samples, &inside, slack),
            Err(RegionError::InvalidInput(_))
        ));
    }
}
