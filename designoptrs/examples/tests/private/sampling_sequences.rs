//! Check the sequence comparison of the sampling lesson.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{ChaCha8Rng, SeedableRng, sequence_svg};
use rand::Rng;

/// Counting only the new block would miss the second Sobol point in each cell.
#[test]
fn doubling_keeps_the_first_block_and_the_random_stream() {
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let mut untouched = rng.clone();
    let plot = sequence_svg(16, &mut rng).unwrap();
    assert_eq!(plot.plotted, 64);
    assert_eq!(plot.skipped, 0);
    assert!(plot.svg.contains("Before 0 to 2"));
    assert!(plot.svg.contains("After 1 to 3"));
    assert!(plot.svg.contains("Before 1"));
    assert!(plot.svg.contains("After 2"));
    assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
}
