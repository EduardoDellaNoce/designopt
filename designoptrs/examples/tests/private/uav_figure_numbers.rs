//! Private tests of the four-digit number text of the UAV figure titles.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::g4;

/// Title numbers use four significant digits, as C `%.4g` and Python `f"{x:.4g}"` do.
#[test]
fn title_numbers_have_four_significant_digits() {
    assert_eq!(g4(-0.01), "-0.01");
    assert_eq!(g4(3_500_000.0), "3.5e+06");
    assert_eq!(g4(166_296_115.3), "1.663e+08");
    assert_eq!(g4(12.0), "12");
}
