//! Behavior tests of the three-dimensional box scene: edges, faces, validation, and coordinate
//! selection.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{BoxSceneStyle, DesignOptError, box_scene};
use std::path::Path;

/// Return the corner set of a polygon as sorted coordinate triples.
fn corner_set(points: &[[f64; 3]]) -> Vec<[u64; 3]> {
    let mut set: Vec<[u64; 3]> = points.iter().map(|p| p.map(f64::to_bits)).collect();
    set.sort_unstable();
    set.dedup();
    set
}

/// The default style draws the twelve edges of the cuboid between its eight corners and no
/// face; with an opacity above zero, two triangles per face cover exactly the six faces of the
/// DesignOptPy `plot_box` (`G020-box-faces.json`, compared as corner sets, exactly).
///
/// Regression: a missing or wrong face.
#[test]
fn box_scene_has_the_twelve_edges_of_the_cuboid() {
    let (lower, upper) = ([0.0, 2.0, -1.0], [1.0, 4.0, 0.0]);
    let scene = box_scene(&lower, &upper, None, &BoxSceneStyle::default()).unwrap();
    assert_eq!(scene.lines.len(), 12);
    assert!(scene.triangles.is_empty());
    for line in &scene.lines {
        for point in line.points {
            for (k, value) in point.iter().enumerate() {
                assert!(*value == lower[k] || *value == upper[k]);
            }
        }
        let differing = (0..3)
            .filter(|&k| line.points[0][k] != line.points[1][k])
            .count();
        assert_eq!(differing, 1, "an edge changes one coordinate");
    }
    let faced = box_scene(
        &lower,
        &upper,
        None,
        &BoxSceneStyle {
            alpha: 0.25,
            ..BoxSceneStyle::default()
        },
    )
    .unwrap();
    assert_eq!(faced.triangles.len(), 12);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G020-box-faces.json");
    let vectors: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = &vectors["cases"][0];
    let mut expected: Vec<Vec<[u64; 3]>> = case["faces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|face| {
            let corners: Vec<[f64; 3]> = face
                .as_array()
                .unwrap()
                .iter()
                .map(|c| std::array::from_fn(|k| c[k].as_f64().unwrap()))
                .collect();
            corner_set(&corners)
        })
        .collect();
    let mut actual: Vec<Vec<[u64; 3]>> = faced
        .triangles
        .chunks(2)
        .map(|pair| {
            let corners: Vec<[f64; 3]> = pair.iter().flat_map(|t| t.points).collect();
            corner_set(&corners)
        })
        .collect();
    expected.sort();
    actual.sort();
    assert_eq!(actual, expected);
    assert!(faced.triangles.iter().all(|t| t.opacity == 0.25));
}

/// Reversed and nonfinite bounds are input errors.
///
/// Regression: a box with a negative extent or a missing bound drawn as geometry.
#[test]
fn box_scene_rejects_reversed_or_nonfinite_bounds() {
    let style = BoxSceneStyle::default();
    let reversed = box_scene(&[0.0, 0.0, 1.0], &[1.0, 1.0, 0.0], None, &style);
    assert!(matches!(reversed, Err(DesignOptError::InvalidInput(_))));
    let missing = box_scene(&[0.0, f64::NAN, 0.0], &[1.0, 1.0, 1.0], None, &style);
    assert!(matches!(missing, Err(DesignOptError::InvalidInput(_))));
}

/// `dimensions` selects the displayed coordinates in the given order.
///
/// Regression: corners built from the first three coordinates whatever the selection.
#[test]
fn box_scene_selects_the_requested_coordinates() {
    let lower = [0.0, 10.0, 20.0, 30.0];
    let upper = [1.0, 11.0, 21.0, 31.0];
    let scene = box_scene(&lower, &upper, Some([3, 0, 1]), &BoxSceneStyle::default()).unwrap();
    for line in &scene.lines {
        for point in line.points {
            assert!(point[0] == 30.0 || point[0] == 31.0);
            assert!(point[1] == 0.0 || point[1] == 1.0);
            assert!(point[2] == 10.0 || point[2] == 11.0);
        }
    }
}
