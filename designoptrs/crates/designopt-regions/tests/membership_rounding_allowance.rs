//! Plane and facet membership labels follow the exact side of the plane in every dimension.
//!
//! The automatic rounding allowance is `K * eps` times the projection magnitude, with
//! `K = max(10, d + 2)` for `d` coordinates. These tests protect against a fixed factor that is too
//! small for many coordinates, and against labels that depend on the batch that holds a row.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2, Axis, array};

/// Return labels and scores of every row alone, for comparison with one batch call.
fn single_row_labels(region: &Region, rows: &Array2<f64>) -> (Vec<bool>, Vec<f64>) {
    rows.axis_iter(Axis(0))
        .map(|row| {
            let result = region.classify(row.insert_axis(Axis(0))).unwrap();
            (result.is_inside[0], result.score[0])
        })
        .unzip()
}

/// A point exactly on a plane is retained in 3 and in 100 coordinates.
///
/// The 100-coordinate point makes the left-to-right projection sum round up: the first term is 1,
/// 98 terms of `-2^-54` each round back to 1 (a tie to even), and the last term cancels the exact
/// sum to zero. The computed projection is `49 * 2^-53` with a magnitude near 2. A fixed factor
/// `10 * eps` allows only `40 * 2^-53`, so it put this point on the removed side.
/// It protects against a return to an allowance that does not grow with the coordinate count.
#[test]
fn planar_labels_follow_the_exact_plane_side() {
    // Three coordinates: dyadic data make the exact and the computed projection zero.
    let cut = PlanarCut::new(
        array![0.5, 0.25, 0.0],
        array![1.0, 2.0, -1.0],
        Array1::ones(3),
    )
    .unwrap();
    let on_plane = array![0.25, 0.375, 0.0];
    assert!(cut.deficit(on_plane.view(), None).unwrap() <= 0.0);
    let removed = array![0.0, 0.0, 0.0];
    assert!(cut.deficit(removed.view(), None).unwrap() > 0.0);

    // One hundred coordinates: an exact zero projection whose computed sum rounds up.
    let dimension = 100;
    let tiny = 2.0_f64.powi(-54);
    let mut point = Array1::from_elem(dimension, tiny);
    point[0] = -1.0;
    point[dimension - 1] = 1.0 - 49.0 * 2.0_f64.powi(-53);
    let cut = PlanarCut::new(
        Array1::zeros(dimension),
        Array1::ones(dimension),
        Array1::ones(dimension),
    )
    .unwrap();
    // The anchor is zero, so the terms are -point. Their exact sum is zero.
    assert!(cut.deficit(point.view(), None).unwrap() <= 0.0);
    let mut outside = point.clone();
    outside[0] = -1.5;
    assert!(cut.deficit(outside.view(), None).unwrap() > 0.0);

    // The label of a row does not depend on the other rows of the batch.
    let domain = DesignBox::new(
        Array1::from_elem(dimension, -2.0),
        Array1::from_elem(dimension, 2.0),
    )
    .unwrap();
    let region = Region::Planar(PlanarRegion::new(domain, vec![cut]).unwrap());
    let rows = ndarray::stack(
        Axis(0),
        &[
            point.view(),
            outside.view(),
            Array1::zeros(dimension).view(),
        ],
    )
    .unwrap();
    let batch = region.classify(rows.view()).unwrap();
    let (labels, scores) = single_row_labels(&region, &rows);
    assert_eq!(batch.is_inside.to_vec(), vec![true, false, true]);
    assert_eq!(batch.is_inside.to_vec(), labels);
    assert_eq!(batch.score.to_vec(), scores);
}

/// Vertices and dyadic points on simplex facets are inside in 3 and 40 coordinates, alone or in a batch.
///
/// It protects against hull labels that reject a point on a facet, and against labels or scores
/// that depend on the other rows of the batch.
#[test]
fn hull_labels_follow_the_exact_facet_side() {
    for dimension in [3, 40] {
        let domain = DesignBox::new(Array1::zeros(dimension), Array1::ones(dimension)).unwrap();
        let mut vertices = Array2::zeros((dimension + 1, dimension));
        for j in 0..dimension {
            vertices[[j + 1, j]] = 0.5;
        }
        let inside = Array1::from_elem(dimension + 1, true);
        let hull = ConvexHullRegion::fit(
            domain,
            vertices.view(),
            inside.view(),
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
        let region = Region::ConvexHull(hull);
        // On the slanted facet sum(x) = 1/2 and on the facets x_j = 0.
        let mut on_facets = Array1::zeros(dimension);
        on_facets[0] = 0.25;
        on_facets[1] = 0.25;
        let mut interior = Array1::from_elem(dimension, 0.0);
        interior[0] = 0.125;
        interior[dimension - 1] = 0.125;
        let mut outside = on_facets.clone();
        outside[0] = 0.375;
        let rows = ndarray::stack(
            Axis(0),
            &[
                vertices.row(1),
                vertices.row(0),
                on_facets.view(),
                interior.view(),
                outside.view(),
            ],
        )
        .unwrap();
        let batch = region.classify(rows.view()).unwrap();
        assert_eq!(
            batch.is_inside.to_vec(),
            vec![true, true, true, true, false],
            "dimension {dimension}"
        );
        let (labels, scores) = single_row_labels(&region, &rows);
        assert_eq!(batch.is_inside.to_vec(), labels);
        assert_eq!(batch.score.to_vec(), scores);
    }
}
