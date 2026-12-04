//! Protect the Matplotlib name table of the workbook color reader.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{COLOR_NAMES, color_from_text};

/// Every table name reads as its own color, also in uppercase when the name has more than one character.
#[test]
fn every_table_name_reads_its_own_color() {
    // An unsorted or repeated table entry would make the binary search miss a valid name.
    for &(name, rgb) in COLOR_NAMES.iter() {
        // A hexadecimal-looking name, such as `bad` or `C13`, is not in the table, so every entry is a true name.
        assert_eq!(color_from_text(name).unwrap(), rgb, "{name}");
        if name.len() > 1 {
            assert_eq!(
                color_from_text(&name.to_uppercase()).unwrap(),
                rgb,
                "{name}"
            );
        }
    }
}
