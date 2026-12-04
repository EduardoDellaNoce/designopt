//! Protect the clipping of the infeasible region of the constraint progress view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::infeasible_region;
use ndarray::Array2;

/// The infeasible region of `c(x, y) = x - 0.5` covers exactly the unit-square half where `c > 0`.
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
