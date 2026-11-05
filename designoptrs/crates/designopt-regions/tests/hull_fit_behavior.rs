//! Convex hull fit coordinates, retained evidence, vertices, growth, and refit labels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, array};

/// Return the unit square of the hull fixtures.
fn square() -> DesignBox {
    DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap()
}

/// Physical coordinates reject strongly anisotropic evidence, and normalized coordinates accept it.
/// Regression: the fit ignored `normalize_variables` and always decided rank in unit-domain coordinates.
#[test]
fn normalize_variables_selects_the_coordinates_of_the_rank_test() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1e12, 1e-12]).unwrap();
    let points = array![[0.0, 0.0], [1e12, 0.0], [0.0, 1e-12], [5e11, 5e-13]];
    let inside = Array1::from_elem(points.nrows(), true);
    let policy = GeometryWorkPolicy::default();
    let physical = ConvexHullRegion::fit(domain.clone(), points.view(), inside.view(), &policy);
    assert!(matches!(
        physical,
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::Degenerate,
            ..
        })
    ));
    let normalized = ConvexHullRegion::fit_with_options(
        domain,
        points.view(),
        inside.view(),
        &policy,
        HullRegionOptions {
            normalize_variables: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((normalized.exact_measure(&policy).unwrap().unwrap() - 0.5).abs() < 1e-12);
}

/// A hull whose physical volume underflows keeps its fit and membership. Only its measure is unavailable.
/// Regression: on the domain `[0, 1e-155]^2`, a triangle with legs `1e-163` has the volume `5e-327`, which
/// underflows to zero. The fit returned `ArithmeticUnavailable`, so a component trial lost its membership,
/// although the facets live in evidence-box coordinates and do not use that volume.
#[test]
fn hull_with_an_underflowing_volume_keeps_membership_and_reports_an_unavailable_measure() {
    let width = 1e-155;
    let domain = DesignBox::new(array![0.0, 0.0], array![width, width]).unwrap();
    let delta = 1e-8;
    let points = array![
        [0.2, 0.2],
        [0.2 + delta, 0.2],
        [0.2, 0.2 + delta],
        [1.0, 1.0]
    ] * width;
    let policy = GeometryWorkPolicy::default();
    let hull = ConvexHullRegion::fit_with_options(
        domain,
        points.view(),
        array![true, true, true, false].view(),
        &policy,
        HullRegionOptions {
            normalize_variables: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        hull.classify(points.view()).unwrap().is_inside,
        array![true, true, true, false]
    );
    assert!(matches!(
        hull.exact_measure(&policy),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            ..
        })
    ));
}

/// Evidence in a small part of a large domain is full-dimensional.
/// Regression: an absolute unit-domain tolerance rejected it, although the three points span a triangle of area 0.5e-16.
#[test]
fn hull_of_small_evidence_in_a_large_domain_is_available() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1e6, 1e6]).unwrap();
    let points = array![[1.0, 1.0], [1.0 + 1e-8, 1.0], [1.0, 1.0 + 1e-8]];
    let policy = GeometryWorkPolicy::default();
    let hull = ConvexHullRegion::fit(
        domain,
        points.view(),
        array![true, true, true].view(),
        &policy,
    )
    .unwrap();
    let measure = hull.exact_measure(&policy).unwrap().unwrap();
    assert!((measure / (0.5 * 1e-16) - 1.0).abs() < 1e-6);
}

/// Every retained inside row of a thin skewed hull classifies inside at zero and automatic tolerance.
#[test]
fn thin_skewed_hull_retains_every_inside_row() {
    let points = array![
        [0.1, 0.1],
        [0.9, 0.900001],
        [0.5, 0.500002],
        [0.3, 0.3000001],
        [0.7, 0.7000005]
    ];
    let inside = Array1::from_elem(points.nrows(), true);
    let policy = GeometryWorkPolicy::default();
    for tolerance in [None, Some(0.0)] {
        let hull = ConvexHullRegion::fit_with_options(
            square(),
            points.view(),
            inside.view(),
            &policy,
            HullRegionOptions {
                classification_tolerance: tolerance,
                ..Default::default()
            },
        )
        .unwrap();
        let labels = hull.classify(points.view()).unwrap().is_inside;
        assert!(labels.iter().all(|label| *label));
    }
}

/// A point in the middle of a straight hull edge is not a vertex.
/// Regression: such a point stayed a vertex, and growth moved it past the line of its neighbors.
#[test]
fn hull_vertices_exclude_a_point_in_the_middle_of_a_straight_edge() {
    let policy = GeometryWorkPolicy::default();
    let points = array![[0.2, 0.2], [0.6, 0.2], [0.8, 0.2], [0.2, 0.8]];
    // Insert the middle point before the far end, so that it first becomes a real vertex.
    let hull = ConvexHullRegion::fit(
        square(),
        points.view(),
        array![true, true, true, true].view(),
        &policy,
    )
    .unwrap();
    assert_eq!(hull.vertices().nrows(), 3);
    assert_eq!(
        hull.definition().unwrap().is_shape(),
        &array![true, false, true, true]
    );
    assert!((hull.exact_measure(&policy).unwrap().unwrap() - 0.18).abs() < 1e-12);
}

/// Growth contains the prior hull and stops at the domain.
#[test]
fn hull_growth_contains_the_prior_hull_and_clips_at_the_domain() {
    let policy = GeometryWorkPolicy::default();
    let points = array![[0.2, 0.2], [0.6, 0.2], [0.2, 0.6], [0.3, 0.3]];
    let hull = ConvexHullRegion::fit(
        square(),
        points.view(),
        array![true, true, true, true].view(),
        &policy,
    )
    .unwrap();
    let grown = hull.expanded(0.1, &policy).unwrap();
    assert!(
        grown
            .classify(points.view())
            .unwrap()
            .is_inside
            .iter()
            .all(|label| *label)
    );
    let measure = |region: &ConvexHullRegion| region.exact_measure(&policy).unwrap().unwrap();
    assert!(measure(&grown) > measure(&hull));
    let clipped = hull.expanded(5.0, &policy).unwrap();
    assert!(
        clipped
            .sampling_box()
            .lower()
            .iter()
            .all(|value| *value >= 0.0)
    );
    assert!(
        clipped
            .sampling_box()
            .upper()
            .iter()
            .all(|value| *value <= 1.0)
    );
    assert!(measure(&clipped) > measure(&grown));
    let normalized = ConvexHullRegion::fit_with_options(
        square(),
        points.view(),
        array![true, true, true, true].view(),
        &policy,
        HullRegionOptions {
            normalize_variables: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        normalized
            .expanded(0.1, &policy)
            .unwrap()
            .options()
            .normalize_variables
    );
}

/// Mixed new labels restrict prior inside rows to the hull of the new inside rows.
#[test]
fn hull_refit_with_mixed_labels_restricts_prior_inside_rows() {
    let policy = GeometryWorkPolicy::default();
    let prior = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let hull = ConvexHullRegion::fit(
        square(),
        prior.view(),
        array![true, true, true, true].view(),
        &policy,
    )
    .unwrap();
    let new_rows = array![[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.9, 0.9]];
    let refit = hull
        .refit(
            new_rows.view(),
            array![true, true, true, false].view(),
            &policy,
        )
        .unwrap();
    assert!((refit.exact_measure(&policy).unwrap().unwrap() - 0.125).abs() < 1e-12);
    let labels = refit
        .classify(array![[1.0, 1.0], [0.1, 0.1]].view())
        .unwrap()
        .is_inside;
    assert_eq!(labels, array![false, true]);
}

/// Rows whose singular values overflow give unavailable arithmetic, not a rank-deficient fit.
/// Ten rows at `(8e307, 0)` with `(0, 0)` and `(0, 8e307)` have finite differences, but the largest
/// singular value, about `sqrt(10) * 8e307`, overflows.
/// Regression: the infinite singular value lowered the computed rank, the fit failed as `Degenerate`, and
/// component trimming rejected the trial as rank-deficient instead of recording unavailable geometry.
#[test]
fn hull_rank_overflow_is_unavailable_arithmetic_not_rank_deficiency() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1e308, 1e308]).unwrap();
    let mut rows = vec![[0.0, 0.0]];
    rows.extend(std::iter::repeat_n([8e307, 0.0], 10));
    rows.push([0.0, 8e307]);
    let points = ndarray::Array2::from(rows);
    let policy = GeometryWorkPolicy::default();
    let fit = ConvexHullRegion::fit(
        domain,
        points.view(),
        Array1::from_elem(points.nrows(), true).view(),
        &policy,
    );
    assert!(matches!(
        fit,
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            ..
        })
    ));
}
