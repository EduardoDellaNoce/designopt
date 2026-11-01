//! Candidate-region policies preserve membership and conservative proposal support.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::{
    CandidateRegion, ConvexHullRegion, CornerCut, CornerRegionOptions, CornerRemovalRegion,
    GeometryWorkPolicy, PlanarCut, PlanarRegion, PlanarRegionOptions, Region, ShapeDefinition,
};
use ndarray::{Array2, array};

/// Protect the three shape policies and the cut-adding-only cadence from changing geometric labels.
#[test]
fn shape_policy_and_redundancy_cadence_leave_current_membership_unchanged() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let cut = PlanarCut::new(array![0.5, 0.5], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    let points = array![
        [0.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.0],
        [0.5, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5]
    ];
    let region = PlanarRegion::from_box(bounds.clone(), bounds, vec![cut])
        .unwrap()
        .with_evidence(points.view())
        .unwrap();
    assert_eq!(region.options().check_redundancy_cadence, 5);
    assert!(
        region
            .definition()
            .unwrap()
            .is_shape()
            .iter()
            .all(|row| !row)
    );
    let labels = region.classify(points.view()).unwrap().is_inside;
    for (policy, anchor) in [
        (ShapeDefinition::Extremes, false),
        (ShapeDefinition::ExtremesAndAnchors, true),
    ] {
        let changed = region
            .clone()
            .with_options(PlanarRegionOptions {
                shape_definition: policy,
                ..region.options().clone()
            })
            .unwrap();
        assert_eq!(changed.classify(points.view()).unwrap().is_inside, labels);
        assert_eq!(changed.definition().unwrap().is_shape()[6], anchor);
    }
    let policy = GeometryWorkPolicy::default();
    let added = PlanarCut::new(array![0.6, 0.0], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    let updated = region
        .updated(Array2::zeros((0, 2)).view(), &[added], false, &policy)
        .unwrap();
    assert_eq!(updated.redundancy_check_count(), 1);
    let refreshed = updated.updated(points.view(), &[], false, &policy).unwrap();
    assert_eq!(refreshed.redundancy_check_count(), 1);
    let grown = refreshed.expanded(0.05, &policy).unwrap();
    assert_eq!(grown.redundancy_check_count(), 1);
}

/// Protect corner proposal containment, strict boundaries, and conservative fallback when a slice proof is capped.
#[test]
fn corner_sampling_box_tightens_without_changing_the_membership_envelope() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let cuts = vec![
        CornerCut::new(array![0.4, 0.6], array![false, false]).unwrap(),
        CornerCut::new(array![0.4, 0.4], array![false, true]).unwrap(),
    ];
    let region = CornerRemovalRegion::from_box(bounds.clone(), bounds.clone(), cuts).unwrap();
    assert_eq!(region.sampling_box().lower(), &array![0.4, 0.0]);
    assert_eq!(region.membership_box().unwrap(), &bounds);
    let points = array![[0.0, 0.5], [0.4, 0.0], [0.4, 0.5], [0.4, 1.0], [1.0, 0.5]];
    let labels = region.classify(points.view()).unwrap().is_inside;
    assert_eq!(labels, array![false, true, true, true, true]);
    let capped = region
        .with_options(CornerRegionOptions {
            sampling_box_maximum_points: 1,
            ..CornerRegionOptions::default()
        })
        .unwrap();
    assert_eq!(capped.sampling_box(), &bounds);
    assert_eq!(capped.classify(points.view()).unwrap().is_inside, labels);
}

/// Protect complete local corner coverage proofs when the global partition exceeds its work cap.
#[test]
fn neighbor_proofs_remove_only_fully_covered_corners() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let target = CornerCut::new(array![0.2, 0.2], array![true, true]).unwrap();
    let other = [
        CornerCut::new(array![0.1, 0.5], array![true, false]).unwrap(),
        CornerCut::new(array![0.1, 0.4], array![true, true]).unwrap(),
    ];
    let region =
        CornerRemovalRegion::from_box(bounds.clone(), bounds.clone(), vec![target.clone()])
            .unwrap()
            .with_options(CornerRegionOptions {
                check_redundancy_cadence: 1,
                redundancy_maximum_cells: 20,
                redundancy_neighbor_count: 2,
                ..CornerRegionOptions::default()
            })
            .unwrap();
    let unpruned = CornerRemovalRegion::from_box(
        bounds.clone(),
        bounds,
        vec![target, other[0].clone(), other[1].clone()],
    )
    .unwrap();
    let pruned = region
        .updated(
            Array2::zeros((0, 2)).view(),
            &other,
            false,
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
    assert!(
        !pruned
            .cuts()
            .iter()
            .any(|cut| cut.anchor() == array![0.2, 0.2])
    );
    let points = Array2::from_shape_fn((49, 2), |(i, j)| {
        let values = [0.0, 0.1, 0.2, 0.4, 0.5, 0.7, 1.0];
        values[if j == 0 { i / 7 } else { i % 7 }]
    });
    assert_eq!(
        pruned.classify(points.view()).unwrap().is_inside,
        unpruned.classify(points.view()).unwrap().is_inside
    );
}

/// Protect exact hull helper labels, full-update equivalence, work metadata, and conservative order fallback.
#[test]
fn hull_trial_reuse_requires_identical_native_inside_order() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let corners = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let policy = GeometryWorkPolicy::default();
    let hull = ConvexHullRegion::fit(
        bounds,
        corners.view(),
        array![true, true, true, true].view(),
        &policy,
    )
    .unwrap();
    let points = array![[0.0, 0.0], [0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [1.0, 1.0]];
    let labels = array![true, true, false, true, true];
    let full = hull.refit(points.view(), labels.view(), &policy).unwrap();
    let region = Region::ConvexHull(hull);
    let work = region
        .trimming_trial_work(points.view(), labels.view(), &policy)
        .unwrap()
        .unwrap();
    assert_eq!(
        (
            work.membership_rows,
            work.classification_calls,
            work.region_constructions
        ),
        (5, 1, 1)
    );
    let trial = region
        .trimming_trial_membership_with_policy(points.view(), labels.view(), &policy)
        .unwrap()
        .unwrap();
    assert_eq!(trial, full.classify(points.view()).unwrap().is_inside);
    let reversed = points.select(ndarray::Axis(0), &[4, 3, 2, 1, 0]);
    assert!(
        region
            .trimming_trial_work(reversed.view(), labels.view(), &policy)
            .unwrap()
            .is_none()
    );
}

/// Protect proposal-bound certificates after narrowing; membership remains independent of cached LP rounding.
#[test]
fn retained_planar_coordinate_optima_keep_conservative_proposal_bounds() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let first = PlanarCut::new(array![0.3, 0.3], array![1.0, 1.0], array![1.0, 1.0]).unwrap();
    let region = PlanarRegion::from_box(bounds.clone(), bounds, vec![first]).unwrap();
    let before = region.sampling_box().clone();
    let second = PlanarCut::new(array![0.2, 0.2], array![1.0, 2.0], array![1.0, 1.0]).unwrap();
    let updated = region
        .updated(
            Array2::zeros((0, 2)).view(),
            &[second],
            false,
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
    assert_eq!(updated.sampling_box(), &before);
    let points = array![[0.0, 0.0], [0.0, 0.6], [0.6, 0.0], [1.0, 1.0]];
    assert_eq!(
        updated.classify(points.view()).unwrap().is_inside,
        array![false, true, true, true]
    );
}
