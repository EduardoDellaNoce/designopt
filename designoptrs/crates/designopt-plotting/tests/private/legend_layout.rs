//! Private tests of the legend grid and the legend key glyphs of the figure frame.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{LegendGrid, handle_spots};

/// A legend grid aligns the entries of each column, as a Matplotlib legend does.
#[test]
fn legend_grid_aligns_the_entries_of_each_column() {
    let grid = LegendGrid::new(&[(0, 50.0), (1, 100.0), (2, 60.0), (3, 90.0)], 250.0, 10.0);
    assert_eq!(grid.rows, [[0, 1], [2, 3]]);
    assert_eq!(grid.lefts, [[0.0, 70.0], [0.0, 70.0]]);
    assert_eq!(grid.width, 170.0);
}

/// Entries of unequal width are packed when a regular grid needs more rows.
#[test]
fn legend_grid_packs_unequal_entries_when_the_grid_needs_more_rows() {
    let items = [
        (0, 200.0),
        (1, 20.0),
        (2, 20.0),
        (3, 20.0),
        (4, 20.0),
        (5, 20.0),
    ];
    let grid = LegendGrid::new(&items, 255.0, 10.0);
    assert_eq!(grid.rows, [vec![0], vec![1, 2, 3, 4, 5]]);
}

/// A key of a small marker draws three glyphs along the handle; a larger one draws one centered glyph.
#[test]
fn key_of_a_small_marker_draws_three_glyphs() {
    // Legend size 10: the handle is 16 pixels long, and three glyphs start below a 1.575-pixel radius.
    assert_eq!(handle_spots(0.0, 5.0, 1.0, 10.0).len(), 3);
    assert_eq!(handle_spots(0.0, 5.0, 3.0, 10.0), [(8.0, 5.0)]);
}
