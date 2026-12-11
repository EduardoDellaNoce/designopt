//! Private tests of the zoom-window checks of the objective landscape.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::segment_meets_window;

/// A level segment that crosses the window with both ends outside it meets the window.
#[test]
fn crossing_segment_meets_the_window() {
    let (x, y) = ((0.45, 0.55), (0.6, 0.9));
    assert!(segment_meets_window([[0.5, 0.5], [0.5, 1.0]], x, y));
    assert!(segment_meets_window([[0.0, 0.0], [1.0, 1.5]], x, y));
    assert!(!segment_meets_window([[0.0, 0.0], [1.0, 0.5]], x, y));
    assert!(!segment_meets_window([[0.6, 0.0], [0.6, 1.0]], x, y));
}
