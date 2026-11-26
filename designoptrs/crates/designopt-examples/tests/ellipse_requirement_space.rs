//! Behavior tests of the two-ellipse requirement-space model: its measures and defaults agree with DesignOptPy,
//! each ellipse center has measure zero, degenerate ellipses or wrong design shapes are input errors, the
//! outline points lie on the ellipse, and the component groups of the lesson options parse as specified.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::DesignOptError;
use designopt_examples::ellipses::{
    EllipseDefinition, TwoEllipses, parse_component_groups, two_ellipses_requirement_space,
};
use ndarray::{Array2, array};

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return a JSON array of numbers as `f64` values.
fn floats(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Return a five-value JSON ellipse row as a checked ellipse.
fn ellipse(value: &serde_json::Value) -> EllipseDefinition {
    EllipseDefinition::from_row(floats(value).try_into().unwrap()).unwrap()
}

/// The measures of both ellipses equal the DesignOptPy values for the default and for two custom ellipses.
///
/// Fixture: `G241-two-ellipses-requirement-space.json`, six designs (both default centers, `[0, 0]`, `[10, 6]`,
/// `[14, 12]`, `[-2, 12]`), once with the defaults and once with the rows `[0, 0, 2, 1, 0.5]` and
/// `[1, -1, 3, 0.5, -1.2]`. The default case also checks that [`TwoEllipses::default`] holds the rows of the
/// DesignOptPy defaults. Tolerance: `1e-12` relative plus `1e-14` absolute per measure; shapes compare exactly.
///
/// Regression: a different rotation sense, axis order, column order, or default ellipse than DesignOptPy.
#[test]
fn two_ellipse_measures_match_the_reference_vectors() {
    let vectors = reference_vector("G241-two-ellipses-requirement-space.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let rows = TwoEllipses {
            performance_ellipse: ellipse(&case["performance_ellipse"]),
            physical_feasibility_ellipse: ellipse(&case["physical_feasibility_ellipse"]),
        };
        let ellipses = if case["uses_defaults"].as_bool().unwrap() {
            assert_eq!(TwoEllipses::default(), rows, "{name}: default ellipses");
            TwoEllipses::default()
        } else {
            rows
        };
        let design_rows = case["designs"].as_array().unwrap();
        let designs = Array2::from_shape_vec(
            (design_rows.len(), 2),
            design_rows.iter().flat_map(floats).collect(),
        )
        .unwrap();
        let response = two_ellipses_requirement_space(designs.view(), &ellipses).unwrap();
        for (measures, key) in [
            (response.performance_measure(), "performance"),
            (
                response.physical_feasibility_measure(),
                "physical_feasibility",
            ),
        ] {
            let expected = floats(&case[key]);
            assert_eq!(measures.dim(), (expected.len(), 1), "{name}: {key} shape");
            for (actual, expected) in measures.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() <= 1e-14 + 1e-12 * expected.abs(),
                    "{name}: {key} {actual} differs from {expected}"
                );
            }
        }
    }
}

/// Each default ellipse center has measure zero in its own column, and invalid inputs are input errors.
///
/// Fixture: the default ellipses with centers `[11, 5]` (performance) and `[5, 6]` (physical feasibility);
/// a performance ellipse with a zero semi-axis, both as a row and as a struct literal; a three-column design matrix.
/// Tolerance: the center measures compare with `1e-14` absolute.
///
/// Regression: accepted degenerate ellipses, accepted designs of a wrong width, or a measure that is not zero at
/// the center of its own ellipse.
#[test]
fn each_ellipse_center_has_measure_zero_and_invalid_ellipses_are_rejected() {
    let ellipses = TwoEllipses::default();
    let response =
        two_ellipses_requirement_space(array![[11.0, 5.0], [5.0, 6.0]].view(), &ellipses).unwrap();
    assert!(response.performance_measure()[[0, 0]].abs() <= 1e-14);
    assert!(response.physical_feasibility_measure()[[1, 0]].abs() <= 1e-14);
    assert!(response.performance_measure()[[1, 0]] > 1.0);
    assert!(response.physical_feasibility_measure()[[0, 0]] > 1.0);

    assert!(matches!(
        EllipseDefinition::from_row([11.0, 5.0, 0.0, 2.0, 1.8]),
        Err(DesignOptError::InvalidInput(_))
    ));
    let degenerate = TwoEllipses {
        performance_ellipse: EllipseDefinition {
            semi_axes: [7.0, 0.0],
            ..ellipses.performance_ellipse
        },
        ..ellipses
    };
    assert!(matches!(
        two_ellipses_requirement_space(array![[10.0, 6.0]].view(), &degenerate),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(matches!(
        two_ellipses_requirement_space(array![[10.0, 6.0, 1.0]].view(), &ellipses),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Every outline point of an ellipse lies on its boundary, and the outline is closed.
///
/// Fixture: the default performance ellipse `[11, 5, 7, 2, 1.8]` with 361 points. Tolerance: each
/// measure within `1e-12` of one; the last point equals the first point.
///
/// Regression: an outline in another rotation sense or axis order than the measure, which would draw the
/// ellipse in the wrong place.
#[test]
fn ellipse_outline_points_lie_on_the_boundary() {
    let ellipses = TwoEllipses::default();
    let outline = ellipses.performance_ellipse.outline(361).unwrap();
    assert_eq!(outline.len(), 361);
    assert_eq!(outline[0], outline[360]);
    let designs =
        Array2::from_shape_vec((361, 2), outline.iter().flatten().copied().collect()).unwrap();
    let response = two_ellipses_requirement_space(designs.view(), &ellipses).unwrap();
    for measure in response.performance_measure() {
        assert!((measure - 1.0).abs() <= 1e-12, "{measure}");
    }
    assert!(matches!(
        ellipses.performance_ellipse.outline(3),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// The comma and plus spellings of the component lesson give the specified groups.
///
/// Fixture: `"0,1"`, `"0+1"`, `"1+0"`, and the invalid texts `"0"`, `"0,0"`, `"0+2"`, and `""`, for two
/// design variables.
///
/// Regression: a wrong component layout from the command line.
#[test]
fn component_groups_parse_plus_and_comma_spellings() {
    assert_eq!(
        parse_component_groups("0,1", 2).unwrap(),
        vec![vec![0], vec![1]]
    );
    assert_eq!(parse_component_groups("0+1", 2).unwrap(), vec![vec![0, 1]]);
    assert_eq!(parse_component_groups("1+0", 2).unwrap(), vec![vec![1, 0]]);
    for text in ["0", "0,0", "0+2", ""] {
        assert!(
            matches!(
                parse_component_groups(text, 2),
                Err(DesignOptError::InvalidInput(_))
            ),
            "{text:?}"
        );
    }
}
