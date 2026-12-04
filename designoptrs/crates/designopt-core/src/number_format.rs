//! Number text in the general format of C `printf` (`%g`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Largest precision that the formatting uses. Every larger precision gives the same text.
///
/// Every finite `f64` has an exact decimal value with at most 767 significant digits, and its decimal exponent
/// lies in `[-324, 308]`. At 800 or more digits, the rounding keeps the exact value, and both the notation
/// choice and the digits stop changing. The Rust formatter panics above precision 65535, so the cap also
/// keeps the function total.
const MAXIMUM_PRECISION: usize = 800;

/// Return the text of `value` with `precision` significant digits in the general format (`%.<precision>g`).
///
/// The C standard names this conversion the *general format*. The text equals the C conversion
/// `%.<precision>g` and Python `'%.*g' % (precision, value)`, so progress records read the same in every
/// language. The function rounds `value` to `precision` significant digits, ties to even on the exact binary
/// value. Let `x` be the decimal exponent of the rounded value. When `x < -4` or `x >= precision`, the text uses
/// exponent notation: the mantissa without trailing zeros, then `e`, the exponent sign, and at least two exponent
/// digits. Otherwise the text uses fixed notation with `precision - 1 - x` decimals, without trailing zeros or a
/// trailing decimal point. The rounded value selects the notation, so the text never shows more digits than
/// requested.
///
/// Every `f64` and every `usize` precision is valid; the function has no error and does not panic. Precision 0
/// counts as 1. NaN gives `nan`, the infinities give `inf` and `-inf`, and a negative zero gives `-0`. A precision
/// above 800 gives the same text as 800, because every finite `f64` has at most 767 significant digits.
///
/// # Examples
///
/// ```
/// use designopt_core::format_general;
///
/// assert_eq!(format_general(1234567.0, 6), "1.23457e+06");
/// assert_eq!(format_general(1.0e-5, 6), "1e-05");
/// assert_eq!(format_general(1.0 / 3.0, 6), "0.333333");
/// assert_eq!(format_general(10.0, 3), "10");
/// assert_eq!(format_general(0.0001, 6), "0.0001");
/// ```
pub fn format_general(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let digits = precision.clamp(1, MAXIMUM_PRECISION);
    // One rounding to `digits` significant digits gives the mantissa and the exponent of the rounded value.
    let scientific = format!("{:.*e}", digits - 1, value);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("Rust exponent formatting always writes an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("Rust exponent formatting writes a decimal integer exponent");
    // `digits` is at most 800, so the conversion to `i32` is exact.
    let digits = digits as i32;
    if exponent < -4 || exponent >= digits {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!(
            "{}e{sign}{:02}",
            without_trailing_zeros(mantissa),
            exponent.unsigned_abs()
        )
    } else {
        // Here -4 <= exponent < digits, so the decimal count lies in [0, digits + 3].
        let decimals = (digits - 1 - exponent) as usize;
        without_trailing_zeros(&format!("{value:.decimals$}")).to_owned()
    }
}

/// Remove the trailing zeros of a decimal fraction, then a trailing decimal point.
///
/// Input: a decimal number text such as `-1.2500` or `40`. Output: the shortened text (`-1.25`, `40`).
/// A text without a decimal point is returned unchanged, so integer zeros stay.
fn without_trailing_zeros(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}
