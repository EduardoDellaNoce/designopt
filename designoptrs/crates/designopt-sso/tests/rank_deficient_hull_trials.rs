//! Component trimming and leanness reject rank-deficient hull trials and keep real failures unavailable.
//!
//! A rank-deficient trial keeps inside rows that cannot span a full-dimensional hull: at most `dimension` rows,
//! or rows that fail the rank test of a hull fit. Its geometry has zero measure, so it is rejected and counted.
//! It is not unavailable geometry, so it does not make the search incomplete.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::{BoundingBoxRegion, ConvexHullRegion, GeometryWorkPolicy, Region};
use designopt_sso::TrimmingPasses;
use designopt_sso::components::{
    ComponentLayout, ComponentTrimData, ComponentTrimResult, ComponentTrimStatus,
    ComponentTrimmingOptions, make_components_lean, trim_components,
};
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the hull of the unit-square corners, fitted on `[0, 1]^2`.
fn unit_square_hull() -> Region {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let corners = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    Region::ConvexHull(
        ConvexHullRegion::fit(
            domain,
            corners.view(),
            Array1::from_elem(4, true).view(),
            &GeometryWorkPolicy::default(),
        )
        .unwrap(),
    )
}

/// Run one single-pass trim of `samples` with rejected row `target`. Every row is useful.
fn trim_single_pass(
    regions: &[Region],
    layout: &ComponentLayout,
    samples: &Array2<f64>,
    target: usize,
) -> ComponentTrimResult {
    let rows = samples.nrows();
    let acceptable = Array1::from_shape_fn(rows, |i| i != target);
    let scores = Array1::from_shape_fn(rows, |i| if i == target { 1.0 } else { -1.0 });
    let options = ComponentTrimmingOptions {
        passes: TrimmingPasses::Single,
        ..ComponentTrimmingOptions::default()
    };
    trim_components(
        regions,
        layout,
        samples.view(),
        acceptable.view(),
        Array1::from_elem(rows, true).view(),
        scores.view(),
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap()
}

/// A hull proposal that keeps one corner or two corners is rejected, and the search stays complete.
///
/// The first component is a box on coordinate 0. The second is the hull of the unit-square corners, which holds the
/// rejected row (0.6, 0.55). The hull proposals toward the corners keep one, two, or three corners. A trial with one
/// or two inside rows is a point or a segment. The box removes the rejected row and keeps every corner.
/// Protects against a rank-deficient trial that is recorded as unavailable: before this rule, the search was
/// incomplete with the geometry-unavailable status, although every proposal was examined.
#[test]
fn rank_deficient_hull_trials_are_rejected_and_keep_the_trim_search_complete() {
    let unit = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let regions = [
        Region::BoundingBox(BoundingBoxRegion::from_box(unit.clone(), unit).unwrap()),
        unit_square_hull(),
    ];
    let samples = array![
        [0.0, 0.0, 0.0],
        [0.2, 1.0, 0.0],
        [0.4, 0.0, 1.0],
        [0.1, 1.0, 1.0],
        [1.0, 0.6, 0.55],
    ];
    let layout = ComponentLayout::new(vec![vec![0], vec![1, 2]], 3).unwrap();
    let result = trim_single_pass(&regions, &layout, &samples, 4);
    assert!(result.rank_deficient_trials > 0);
    assert_eq!(result.unavailable_trials, 0);
    assert!(result.search_complete);
    assert_eq!(result.status, ComponentTrimStatus::Complete);
    assert_eq!(result.geometry_status, None);
    assert_eq!(result.residual_exclusions, 0);
    assert_eq!(result.retained_viable, 4);
}

/// A hull trial with full-rank inside rows that fails its fit stays unavailable, and the search is incomplete.
///
/// The prior hull holds the triangle (0, 0), (1, 0), (1, 1) and the row (0.5, 0.5 - 1e-14) just below its diagonal.
/// The proposals that remove the rejected row (1, 0) keep the other three rows. Those rows pass the rank test,
/// but they lie within the construction tolerance of one line, so the hull fit fails with a degenerate status.
/// That is a real failure on full-rank rows, not a rank-deficient trial.
/// Protects against a rank rule that hides a real fit failure and reports a complete search.
#[test]
fn full_rank_hull_trial_failure_stays_unavailable_and_makes_the_search_incomplete() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let samples = array![[0.0, 0.0], [1.0, 1.0], [0.5, 0.5 - 1e-14], [1.0, 0.0]];
    let hull = ConvexHullRegion::fit(
        domain,
        samples.view(),
        Array1::from_elem(4, true).view(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let layout = ComponentLayout::new(vec![vec![0, 1]], 2).unwrap();
    let result = trim_single_pass(&[Region::ConvexHull(hull)], &layout, &samples, 3);
    assert!(result.unavailable_trials > 0);
    assert_eq!(result.rank_deficient_trials, 0);
    assert!(!result.search_complete);
    assert_eq!(result.status, ComponentTrimStatus::GeometryUnavailable);
    assert_eq!(
        result.geometry_status,
        Some(designopt_regions::GeometryStatus::Degenerate)
    );
}

/// A leanness proposal whose hull update keeps one or two corners is rejected, and leanness stays complete.
///
/// The hull of the unit-square corners holds the non-useful row (0.6, 0.55). Every corner is useful, so it is
/// protected. The proposals that remove the row keep one, two, or three corners. Removing a corner is never safe,
/// so the region stays the same. The trials with one or two inside rows are rank-deficient.
/// Protects against a rank-deficient leanness trial that is recorded as unavailable and makes leanness incomplete.
#[test]
fn rank_deficient_leanness_trials_are_rejected_and_keep_leanness_complete() {
    let samples = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.6, 0.55]];
    let data = ComponentTrimData {
        samples: samples.clone(),
        acceptable: Array1::from_elem(5, true),
        useful: array![true, true, true, true, false],
        score: array![-1.0, -1.0, -1.0, -1.0, 1.0],
        is_auxiliary: Array1::from_elem(5, false),
    };
    let result = make_components_lean(
        &[unit_square_hull()],
        &ComponentLayout::new(vec![vec![0, 1]], 2).unwrap(),
        &data,
        &ComponentTrimmingOptions::default(),
    )
    .unwrap();
    assert!(result.rank_deficient_trials > 0);
    assert_eq!(result.unavailable_trials, 0);
    assert!(result.search_complete);
    assert_eq!(result.status, ComponentTrimStatus::Complete);
    assert_eq!(result.cuts_applied, 0);
    assert_eq!(result.protected_rows, 4);
}
