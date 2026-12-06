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

/// A large coordinate offset does not merge the endpoints of a small outline.
#[test]
fn outline_keeps_a_small_shape_far_from_the_origin() {
    let y = 1e14;
    let edges = [
        [[0.0, y], [100.0, y]],
        [[100.0, y], [100.0, y + 1.0]],
        [[100.0, y + 1.0], [0.0, y + 1.0]],
        [[0.0, y + 1.0], [0.0, y]],
    ];
    let paths = outline_paths(&edges, [100.0, 1.0]);
    assert_eq!(paths.len(), 1);
    assert_eq!(
        paths[0].len(),
        5,
        "a closed rectangle repeats its first point"
    );
}
