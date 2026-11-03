//! Candidate-region policies preserve membership and conservative proposal support.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, ConvexHullRegion, CornerCut, CornerRegionOptions,
    CornerRemovalRegion, GeometryWorkPolicy, HullRegionOptions, PlanarCut, PlanarRegion,
    PlanarRegionOptions, PlanarTrimmingOptions, Region, ShapeDefinition, TrialMembershipRule,
    planar_trimming_candidates,
};
use ndarray::{Array1, Array2, array};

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
        .updated(Array2::zeros((0, 2)).view(), &[added], false)
        .unwrap();
    assert_eq!(updated.redundancy_check_count(), 1);
    let refreshed = updated.updated(points.view(), &[], false).unwrap();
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
        .updated(Array2::zeros((0, 2)).view(), &other, false)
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

/// With `fast_trial_membership`, the single-fit hull trial equals the full refit for unsorted and duplicate rows.
/// Without the option, the hull gives no trial membership, so the full trial runs.
/// Regression: the shortcut fired only for sorted unique inside rows, so a real workflow fitted twice.
/// The removed rows lie inside the kept hull, so the guarded shortcut does not apply.
#[test]
fn hull_trial_membership_equals_the_full_refit_for_unsorted_and_duplicate_rows() {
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
    let cases = [
        (
            array![[1.0, 1.0], [0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]],
            array![true, true, false, true, true],
        ),
        (
            array![
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.9, 0.9],
                [0.9, 0.9]
            ],
            array![true, true, true, true, true, false],
        ),
    ];
    let exact = Region::ConvexHull(hull.clone());
    let fast_options = HullRegionOptions {
        fast_trial_membership: true,
        ..hull.options().clone()
    };
    let hull = hull.with_options(fast_options).unwrap();
    let region = Region::ConvexHull(hull.clone());
    for (points, labels) in cases {
        assert_eq!(
            exact
                .trimming_trial_membership(points.view(), labels.view(), &policy)
                .unwrap(),
            None
        );
        let full = hull.refit(points.view(), labels.view(), &policy).unwrap();
        let trial = region
            .trimming_trial_membership(points.view(), labels.view(), &policy)
            .unwrap()
            .expect("every prior inside row occurs in the trial rows");
        assert_eq!(trial.rule, TrialMembershipRule::HullSingleFit);
        assert_eq!(
            trial.is_inside,
            full.classify(points.view()).unwrap().is_inside
        );
    }
    let missing = array![[0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]];
    let labels = array![true, false, true, true];
    assert_eq!(
        region
            .trimming_trial_membership(missing.view(), labels.view(), &policy)
            .unwrap(),
        None
    );
}

/// Without earlier evidence, a hull trial is one fit already, so the single-fit shortcut does not apply.
/// Regression: an uninitialized hull on `[0, 1]^4` reported `HullSingleFit` for an ordinary one-fit trial,
/// so component trimming counted it as a shortcut. Four coordinates exclude the guarded shortcut.
#[test]
fn hull_without_earlier_evidence_gives_no_single_fit_shortcut() {
    let bounds = DesignBox::new(Array1::zeros(4), Array1::ones(4)).unwrap();
    let mut rows = Array2::zeros((6, 4));
    for j in 0..4 {
        rows[[j + 1, j]] = 1.0;
    }
    rows.row_mut(5).fill(1.0);
    let labels = array![true, true, true, true, true, false];
    let hull = ConvexHullRegion::new(bounds)
        .unwrap()
        .with_options(HullRegionOptions {
            fast_trial_membership: true,
            ..HullRegionOptions::default()
        })
        .unwrap();
    let trial = Region::ConvexHull(hull)
        .trimming_trial_membership(rows.view(), labels.view(), &GeometryWorkPolicy::default())
        .unwrap();
    assert_eq!(trial, None);
}

/// A hull trial update is rank-deficient when its inside rows cannot span a full-dimensional hull.
///
/// The prior hull holds the unit-square corners, and the trial rows add the center. One kept corner is a point,
/// two kept corners are a segment, and two corners with the center lie on one line. Those trials are rank-deficient.
/// Three corners span a triangle, so that trial is not rank-deficient. A box has no rank-deficient trials.
/// Regression: component trimming could not separate these zero-measure trials from unavailable geometry.
#[test]
fn hull_trial_rank_deficiency_follows_the_rank_test_of_its_fits() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let corners = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let policy = GeometryWorkPolicy::default();
    let hull = Region::ConvexHull(
        ConvexHullRegion::fit(
            bounds.clone(),
            corners.view(),
            Array1::from_elem(4, true).view(),
            &policy,
        )
        .unwrap(),
    );
    let rows = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]];
    let cases = [
        (array![true, false, false, false, false], true),
        (array![true, true, false, false, false], true),
        (array![true, false, false, true, true], true),
        (array![true, true, true, false, false], false),
    ];
    for (labels, expected) in cases {
        let rank_deficient = hull
            .trimming_trial_is_rank_deficient(rows.view(), labels.view(), &policy)
            .unwrap();
        assert_eq!(rank_deficient, expected, "labels {labels}");
        let update = hull.apply_trimmings_trial(rows.view(), labels.view(), &[], true, &policy);
        assert_eq!(update.is_err(), expected, "labels {labels}");
    }
    let unit = Region::BoundingBox(BoundingBoxRegion::from_box(bounds.clone(), bounds).unwrap());
    let labels = array![true, false, false, false, false];
    assert!(
        !unit
            .trimming_trial_is_rank_deficient(rows.view(), labels.view(), &policy)
            .unwrap()
    );
}

/// Exact masks equal the applied membership of current members, without a trial region.
/// Regression: no native helper existed, so each proposal built and classified one trial region.
#[test]
fn proposal_masks_equal_applied_membership_for_planar_and_corner_regions() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let rows = array![[0.1, 0.1], [0.2, 0.8], [0.8, 0.2], [0.5, 0.5], [0.9, 0.9]];
    let keep = array![true, true, true, true, false];
    let policy = GeometryWorkPolicy::default();
    let regions = [
        Region::Planar(
            PlanarRegion::from_box(bounds.clone(), bounds.clone(), vec![])
                .unwrap()
                .with_evidence(rows.view())
                .unwrap(),
        ),
        Region::CornerRemoval(
            CornerRemovalRegion::from_box(bounds.clone(), bounds.clone(), vec![])
                .unwrap()
                .with_evidence(rows.view())
                .unwrap(),
        ),
    ];
    for region in regions {
        let inside = region.classify(rows.view()).unwrap().is_inside;
        let proposals = region
            .propose_trimming(
                rows.view(),
                4,
                keep.view(),
                &Default::default(),
                &Default::default(),
                &policy,
            )
            .unwrap();
        assert!(!proposals.is_empty());
        for proposal in proposals {
            let membership = region
                .proposal_membership(inside.view(), proposal.removal.view())
                .unwrap()
                .unwrap();
            let applied = region
                .apply_trimming(rows.view(), keep.view(), &proposal.cut, &policy)
                .unwrap();
            assert_eq!(membership, applied.classify(rows.view()).unwrap().is_inside);
        }
    }
    let detached = Region::CornerRemoval(
        CornerRemovalRegion::from_box(bounds.clone(), bounds, vec![])
            .unwrap()
            .with_options(CornerRegionOptions {
                detach_tolerance: 0.1,
                ..CornerRegionOptions::default()
            })
            .unwrap(),
    );
    assert_eq!(
        detached
            .proposal_membership(array![true].view(), array![false].view())
            .unwrap(),
        None
    );
}

/// One coordinate proposes the normal -1 first, so an exact cost tie has one documented winner.
/// Regression: normals kept the order found, so an exact cost tie could select another cut.
#[test]
fn one_dimensional_planar_proposals_order_the_normals_negative_first() {
    let rows = array![[0.5], [0.8], [0.2]];
    let keep = array![false, true, true];
    let proposals = planar_trimming_candidates(
        rows.view(),
        0,
        keep.view(),
        &PlanarTrimmingOptions::default(),
    )
    .unwrap();
    let normals: Vec<f64> = proposals
        .iter()
        .map(|proposal| match &proposal.cut {
            designopt_regions::RegionCut::Planar(cut) => cut.inward_normal()[0],
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(normals, vec![-1.0, 1.0]);
}

/// An evidence refresh without cuts keeps earlier extrema and anchors of a corner region.
/// Regression: the refresh replaced the evidence, so later shape rows lost the anchors.
#[test]
fn empty_cut_refresh_keeps_corner_anchors_and_earlier_extrema() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let cut = CornerCut::new(array![0.7, 0.7], array![true, true]).unwrap();
    let region = Region::CornerRemoval(
        CornerRemovalRegion::from_box(bounds.clone(), bounds, vec![])
            .unwrap()
            .with_evidence(array![[0.0, 0.0], [1.0, 0.0]].view())
            .unwrap()
            .updated(Array2::zeros((0, 2)).view(), &[cut], false)
            .unwrap(),
    );
    let new_rows = array![[0.4, 0.4]];
    let refreshed = region
        .apply_trimmings(
            new_rows.view(),
            array![true].view(),
            &[],
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
    let definition = refreshed.definition().unwrap();
    let has_row = |expected: [f64; 2]| {
        definition
            .samples()
            .rows()
            .into_iter()
            .position(|row| row[0] == expected[0] && row[1] == expected[1])
    };
    assert!(has_row([0.0, 0.0]).is_some());
    assert!(has_row([0.4, 0.4]).is_some());
    let anchor = has_row([0.7, 0.7]).expect("the refresh keeps the anchor row");
    assert!(definition.is_shape()[anchor]);
}

/// Axis-aligned cuts give the exact box without rounding widening.
/// Growth with plane-direction motion gives the grown envelope. Oblique cuts stay conservative.
/// Regression: every cut used a linear program, which widened axis-aligned faces by a rounding allowance.
#[test]
fn planar_sampling_box_uses_exact_axis_faces_and_keeps_conservative_oblique_bounds() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let axis = PlanarCut::new(array![0.25, 0.0], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    let region = PlanarRegion::from_box(bounds.clone(), bounds.clone(), vec![axis]).unwrap();
    assert_eq!(region.sampling_box().lower(), &array![0.25, 0.0]);
    let oblique = PlanarCut::new(array![0.3, 0.3], array![1.0, 1.0], array![1.0, 1.0]).unwrap();
    let region = PlanarRegion::from_box(bounds.clone(), bounds, vec![oblique])
        .unwrap()
        .with_evidence(array![[0.5, 0.5], [0.9, 0.9]].view())
        .unwrap();
    let before = region.sampling_box().clone();
    assert!(before.lower().iter().all(|value| *value < 1e-12));
    let second = PlanarCut::new(array![0.2, 0.2], array![1.0, 2.0], array![1.0, 1.0]).unwrap();
    let updated = region
        .updated(Array2::zeros((0, 2)).view(), &[second], false)
        .unwrap();
    assert_eq!(updated.sampling_box(), &before);
    let points = array![[0.0, 0.0], [0.0, 0.6], [0.6, 0.0], [1.0, 1.0]];
    assert_eq!(
        updated.classify(points.view()).unwrap().is_inside,
        array![false, true, true, true]
    );
    let grown = updated
        .expanded(0.05, &GeometryWorkPolicy::default())
        .unwrap();
    assert_eq!(grown.sampling_box(), grown.membership_box().unwrap());
}

/// A normalization that is not positive could reverse the retained side, so construction rejects it.
#[test]
fn planar_cuts_require_positive_normalization() {
    for scale in [0.0, -1.0] {
        assert!(PlanarCut::new(array![0.5], array![1.0], array![scale]).is_err());
    }
}
