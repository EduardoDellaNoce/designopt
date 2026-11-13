//! Label-only corner membership gives the labels of the scored membership.
//!
//! It protects against a comparison path that disagrees with the signed differences on anchor
//! coordinates, on envelope faces, on signed zeros, or in another dimension.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Random rows, rows on anchor coordinates, and rows on envelope faces get equal labels from both paths.
/// It protects against a label-only path that differs from the scored labels at a tie or a face.
#[test]
fn labels_without_score_equal_scored_labels() {
    let mut rng = ChaCha8Rng::seed_from_u64(44);
    for dimension in [1_usize, 2, 3, 5] {
        let domain = DesignBox::new(Array1::zeros(dimension), Array1::ones(dimension)).unwrap();
        let envelope = DesignBox::new(
            Array1::from_elem(dimension, 0.125),
            Array1::from_elem(dimension, 0.875),
        )
        .unwrap();
        let cuts: Vec<CornerCut> = (0..6)
            .map(|_| {
                // Anchors lie toward the removed corner, so the center row 0.5 always stays inside.
                let direction = Array1::from_shape_fn(dimension, |_| rng.random::<bool>());
                let anchor = Array1::from_shape_fn(dimension, |j| {
                    let step = f64::from(rng.random_range(1_u8..4)) / 8.0;
                    if direction[j] { 0.5 + step } else { 0.5 - step }
                });
                CornerCut::new(anchor, direction).unwrap()
            })
            .collect();
        let region = CornerRemovalRegion::from_box(domain, envelope, cuts).unwrap();
        // Dyadic grid rows hit anchor coordinates and envelope faces exactly; random rows fill the rest.
        let mut rows = Array2::from_shape_fn((200, dimension), |_| rng.random::<f64>());
        for i in 0..100 {
            for j in 0..dimension {
                rows[[i, j]] = f64::from(rng.random_range(0_u8..9)) / 8.0;
            }
        }
        rows[[0, 0]] = -0.0;
        rows.row_mut(1).fill(0.5);
        let scored = region.classify(rows.view()).unwrap().is_inside;
        let labels = region.inside_labels(rows.view()).unwrap();
        assert_eq!(labels, scored, "dimension {dimension}");
        assert!(labels.iter().any(|inside| *inside), "dimension {dimension}");
        assert!(
            labels.iter().any(|inside| !*inside),
            "dimension {dimension}"
        );
        let without_envelope = region
            .inside_labels_with_options(rows.view(), false)
            .unwrap();
        let scored_without_envelope = region
            .classify_with_options(rows.view(), false)
            .unwrap()
            .is_inside;
        assert_eq!(without_envelope, scored_without_envelope);
        // The owned region variant dispatches to the same label path.
        let owned = Region::CornerRemoval(region);
        assert_eq!(owned.inside_labels(rows.view()).unwrap(), scored);
    }
}
