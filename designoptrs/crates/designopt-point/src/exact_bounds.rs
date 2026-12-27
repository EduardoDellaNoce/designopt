//! Directed rounding for bounds computed from the exact values of finite binary inputs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use num_rational::BigRational;
use num_traits::ToPrimitive;

/// Represent the supplied binary value without decimal conversion.
pub(crate) fn exact(x: f64) -> BigRational {
    BigRational::from_float(x).expect("a finite coefficient or observation")
}

/// Round a finite rational toward positive infinity, leaving an overflow unavailable.
pub(crate) fn upward(value: BigRational) -> Option<f64> {
    let candidate = value.to_f64()?;
    if !candidate.is_finite() {
        return None;
    }
    let rounded = if exact(candidate) < value {
        candidate.next_up()
    } else {
        candidate
    };
    rounded.is_finite().then_some(rounded)
}

/// Absolute and relative gaps must not round down across a stopping threshold.
pub(crate) fn checked_gaps(upper: f64, lower: Option<f64>) -> (Option<f64>, Option<f64>) {
    let Some(lower) = lower.filter(|&x| x.is_finite() && upper.is_finite() && x <= upper) else {
        return (None, None);
    };
    let gap = exact(upper) - exact(lower);
    let relative = &gap / exact(upper.abs().max(1.0));
    (upward(gap), upward(relative))
}
