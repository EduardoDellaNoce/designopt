//! Private tests of the four-digit number text of the UAV figure titles.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::g4;

/// Title numbers use four significant digits, as C `%.4g` and Python `f"{x:.4g}"` do.
///
/// Fixture: the four examples of the figure contract. Expected (exact text): `-0.01` gives `-0.01`, `3500000`
/// gives `3.5e+06`, `166296115.3` gives `1.663e+08`, and `12.0` gives `12`.
/// Regression: a title with another digit count or exponent form than the DesignOptPy title.
#[test]
fn title_numbers_have_four_significant_digits() {
    assert_eq!(g4(-0.01), "-0.01");
    assert_eq!(g4(3_500_000.0), "3.5e+06");
    assert_eq!(g4(166_296_115.3), "1.663e+08");
    assert_eq!(g4(12.0), "12");
}
