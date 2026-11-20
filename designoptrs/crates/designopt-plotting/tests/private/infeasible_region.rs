//! Protect the clipping of the infeasible region of the constraint progress view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::infeasible_region;
use ndarray::Array2;

/// For a 3 by 3 grid of `c(x, y) = x - 0.5` on `[0, 1]^2`, the region polygons (data units) have a
/// total shoelace area of 0.5 within `1e-12`, and every vertex has `x >= 0.5 - 1e-12`. The SVG
/// holds screen coordinates only, so this test reads the private helper.
///
/// Regression: shading the feasible side, or a region that loses or doubles the clipped parts.
#[test]
fn infeasible_region_covers_the_positive_inequality_area() {
    let nodes = [0.0, 0.5, 1.0];
    let grid = Array2::from_shape_fn((3, 3), |(_, column)| nodes[column] - 0.5);
    let polygons = infeasible_region(&nodes, &nodes, &[grid.view()]);
    let area: f64 = polygons
        .iter()
        .map(|polygon| {
            let twice: f64 = (0..polygon.len())
                .map(|i| {
                    let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
                    a[0] * b[1] - b[0] * a[1]
                })
                .sum();
            0.5 * twice
        })
        .sum();
    assert!((area - 0.5).abs() <= 1e-12, "area {area}");
    assert!(
        polygons
            .iter()
            .flatten()
            .all(|vertex| vertex[0] >= 0.5 - 1e-12)
    );
}
