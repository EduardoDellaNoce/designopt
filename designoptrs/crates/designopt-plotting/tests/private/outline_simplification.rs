//! Private tests of the outline simplification of the slice regions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::outline_paths;

/// A corner on the axis with the small span stays when the other axis spans 100 times more.
#[test]
fn outline_keeps_corners_of_the_axis_with_the_small_span() {
    let edges = [
        [[0.0, 0.0], [50.0, 0.0]],
        [[50.0, 0.0], [50.0, 0.2]],
        [[50.0, 0.2], [100.0, 0.2]],
    ];
    let paths = outline_paths(&edges, [100.0, 1.0]);
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].len(), 4, "the step of 0.2 is 20 % of the y span");
}
