//! Private tests of the number text and the tick labels of the figure frame.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Axis, Ticks, number};

/// The number text rounds to three significant digits first, as DesignOptPy does.
#[test]
fn number_rounds_to_three_significant_digits_before_choosing_its_form() {
    assert_eq!(number(3609.5), "3610");
    assert_eq!(number(1118.0), "1120");
    assert!(number(99960.0).starts_with("1×10<tspan"));
}

/// Automatic ticks label every tick with one decimal count; whole numbers have no decimals.
#[test]
fn tick_labels_share_the_decimals_of_the_step_and_drop_them_on_whole_numbers() {
    let quarters = Ticks::new(
        Axis {
            low: 0.0,
            high: 1.0,
        },
        4,
        false,
    );
    assert_eq!(quarters.labels, ["0", "0.25", "0.50", "0.75", "1"]);
    let halves = Ticks::new(
        Axis {
            low: -1.0,
            high: 1.0,
        },
        4,
        false,
    );
    assert_eq!(halves.labels, ["−1", "−0.5", "0", "0.5", "1"]);
}
