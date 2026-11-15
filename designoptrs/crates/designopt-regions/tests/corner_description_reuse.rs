//! Repeated exact corner measures and corner comparisons give the results of a fresh calculation.
//!
//! They protect against a reused exact measure or reused boundary faces that survive a change of the
//! envelope or the cuts, and against a reuse that drops the cell cap or the reported partition work.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::array;

/// Return a two-coordinate corner region with two strict cuts inside the envelope `[0.1, 0.9]^2`.
fn corner_region() -> CornerRemovalRegion {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let envelope = DesignBox::new(array![0.1, 0.1], array![0.9, 0.9]).unwrap();
    let cuts = vec![
        CornerCut::new(array![0.6, 0.7], array![true, true]).unwrap(),
        CornerCut::new(array![0.3, 0.25], array![false, false]).unwrap(),
    ];
    CornerRemovalRegion::from_box(domain, envelope, cuts).unwrap()
}

/// Return a region built from nothing but the domain, envelope, and cuts of `region`.
fn fresh_copy(region: &CornerRemovalRegion) -> CornerRemovalRegion {
    CornerRemovalRegion::from_box(
        region.bounds().clone(),
        region.membership_box().unwrap().clone(),
        region.cuts().to_vec(),
    )
    .unwrap()
}

/// The exact measure repeats bit for bit, keeps its cell cap, and follows growth and new cuts.
#[test]
fn repeated_exact_measures_equal_fresh_measures() {
    let policy = GeometryWorkPolicy::default();
    let region = corner_region();
    let first = region.exact_measure(&policy).unwrap().unwrap();
    assert_eq!(region.exact_measure(&policy).unwrap(), Some(first));
    assert_eq!(region.clone().exact_measure(&policy).unwrap(), Some(first));
    // The partition of this region has nine cells. A smaller cap still returns no exact value.
    let capped = GeometryWorkPolicy {
        maximum_cells: Some(8),
        ..GeometryWorkPolicy::default()
    };
    assert_eq!(region.exact_measure(&capped).unwrap(), None);

    let grown = region.expanded(0.05, &policy).unwrap();
    let cut = region
        .clone()
        .with_cut(CornerCut::new(array![0.5, 0.2], array![true, false]).unwrap())
        .unwrap();
    for changed in [grown, cut] {
        let value = changed.exact_measure(&policy).unwrap().unwrap();
        assert_ne!(value.to_bits(), first.to_bits());
        let fresh = fresh_copy(&changed)
            .exact_measure(&policy)
            .unwrap()
            .unwrap();
        assert_eq!(value.to_bits(), fresh.to_bits());
    }
}

/// A repeated corner comparison gives the same change and the same partition work as the first one,
/// and a comparison of a changed region equals the comparison of a fresh copy.
#[test]
fn repeated_corner_comparisons_keep_faces_and_work() {
    let policy = GeometryWorkPolicy::default();
    let prior = Region::CornerRemoval(corner_region());
    let current = Region::CornerRemoval(corner_region().expanded(0.05, &policy).unwrap());
    let first = geometry_change_evidence(&prior, &current, &policy).unwrap();
    let second = geometry_change_evidence(&prior, &current, &policy).unwrap();
    assert!(first.complete && first.change.is_some_and(|change| change > 0.0));
    assert_eq!(first.change, second.change);
    assert_eq!(first.geometry_cells, second.geometry_cells);
    assert!(first.geometry_cells > 0);

    let Region::CornerRemoval(source) = &current else {
        unreachable!()
    };
    let changed = source
        .clone()
        .with_cut(CornerCut::new(array![0.4, 0.8], array![false, true]).unwrap())
        .unwrap();
    let fresh = fresh_copy(&changed);
    let reused =
        geometry_change_evidence(&current, &Region::CornerRemoval(changed), &policy).unwrap();
    let rebuilt =
        geometry_change_evidence(&current, &Region::CornerRemoval(fresh), &policy).unwrap();
    assert_eq!(reused.change, rebuilt.change);
    assert_eq!(reused.geometry_cells, rebuilt.geometry_cells);
    assert_eq!(
        corner_boundary_faces(source, &policy).unwrap(),
        corner_boundary_faces(&fresh_copy(source), &policy).unwrap()
    );
}
