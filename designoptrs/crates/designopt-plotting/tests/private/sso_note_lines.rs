//! Private tests of the caption note wrap of the SSO figure frame.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::note_lines;
use crate::FigureText;
use crate::style::FigureColumn;

/// A note that needs two lines breaks after its comma, not inside a clause.
#[test]
fn note_breaks_after_a_clause() {
    let size = FigureText::for_column(FigureColumn::Single).legend;
    let note = "iteration $V$: weighted by the sampled useful fraction, so trimming can raise it";
    assert_eq!(
        note_lines(note, 340.0, size),
        [
            "iteration $V$: weighted by the sampled useful fraction,",
            "so trimming can raise it"
        ]
    );
}
