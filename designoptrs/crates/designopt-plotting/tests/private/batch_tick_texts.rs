//! Private tests of the fixed tick texts of the SSO batch and comparison views.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::tick_texts;
use crate::sso_comparison::nice_ticks;
use crate::sso_frame::TickSpec;

/// Fixed ticks share the decimals of the axis; a whole number has none (#36).
#[test]
fn fixed_tick_texts_write_whole_numbers_without_decimals() {
    assert_eq!(tick_texts(&[0.05, 0.1, 1.0]), ["0.05", "0.10", "1"]);
    assert_eq!(tick_texts(&[-1.0, -0.5, -0.0]), ["-1", "-0.5", "0"]);
    let TickSpec::Fixed(item_ticks) = nice_ticks(0.0, 1.0, 4) else {
        panic!("nice ticks of a finite range are fixed");
    };
    let texts: Vec<&str> = item_ticks.iter().map(|(_, text)| text.as_str()).collect();
    assert_eq!(texts, ["0", "0.25", "0.50", "0.75", "1"]);
}
