//! Protect the planar trimming proposals of one target when its normals run on several workers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_regions::{
    PARALLEL_PLANAR_WORK, PlanarTrimmingOptions, RegionCut, TrimmingProposal,
    planar_trimming_candidates_with_tolerance,
};
use ndarray::{Array1, Array2};

/// Return the bit patterns of the anchor, the normal, and the scale of a planar proposal.
fn cut_bits(proposal: &TrimmingProposal) -> Vec<u64> {
    let RegionCut::Planar(cut) = &proposal.cut else {
        panic!("a planar search returns planar cuts");
    };
    cut.anchor()
        .iter()
        .chain(cut.inward_normal())
        .chain(cut.normalization())
        .map(|value| value.to_bits())
        .collect()
}

/// Three workers return the proposals of one worker, in the same order and bit for bit.
/// The fixture is above `PARALLEL_PLANAR_WORK`, so the threads run.
/// Protects against a parallel loop that reorders normals or changes a cut or a mask.
#[test]
fn planar_proposals_are_the_same_for_three_workers() {
    let rows = 300;
    let samples = Array2::from_shape_fn((rows, 3), |(i, j)| {
        ((i * (11 + 4 * j) + 3 * j) % 307) as f64 / 307.0
    });
    // Every row except the target and each seventh row is a preferred keep row.
    let keep = Array1::from_shape_fn(rows, |i| i != 0 && i % 7 != 0);
    let serial_options = PlanarTrimmingOptions::default();
    let parallel_options = PlanarTrimmingOptions {
        workers: WorkerCount::new(3).expect("three is positive"),
        ..PlanarTrimmingOptions::default()
    };
    for tolerance in [None, Some(1e-9)] {
        let serial = planar_trimming_candidates_with_tolerance(
            samples.view(),
            0,
            keep.view(),
            &serial_options,
            tolerance,
        )
        .expect("finite rows give proposals");
        let parallel = planar_trimming_candidates_with_tolerance(
            samples.view(),
            0,
            keep.view(),
            &parallel_options,
            tolerance,
        )
        .expect("finite rows give proposals");
        assert!(serial.len() * samples.nrows() >= PARALLEL_PLANAR_WORK);
        assert_eq!(serial.len(), parallel.len());
        for (first, second) in serial.iter().zip(&parallel) {
            assert_eq!(first.removal, second.removal);
            assert_eq!(cut_bits(first), cut_bits(second));
        }
    }
}
