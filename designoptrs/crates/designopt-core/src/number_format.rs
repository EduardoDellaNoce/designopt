//! Number text in the general format of C `printf`, for progress records that both implementations write.
//!
//! Behavior: [`format_general`] writes a double-precision value with a given number of significant digits.
//! Small and large magnitudes use exponent notation, the others use fixed notation, and trailing zeros are removed.
//! The text equals the C conversion `%.<precision>g` and Python `'%.*g' % (precision, value)`.
//!
//! Theory: the C standard names this conversion the *general format*. It first rounds the value to the
//! requested significant digits. The decimal exponent of that rounded value selects the notation, so the
//! notation never shows more digits than were requested. DesignOptPy writes its progress records with
//! `%.6g` and `%.3g`, so DesignOptRs uses the same rule to write the same record text.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Largest precision that the formatting uses. Every larger precision gives the same text.
///
/// Every finite `f64` has an exact decimal value with at most 767 significant digits, and its decimal exponent
/// lies in `[-324, 308]`. At 800 or more digits, the rounding keeps the exact value, and both the notation
/// choice and the digits stop changing. The Rust formatter panics above precision 65535, so the cap also
/// keeps the function total.
const MAXIMUM_PRECISION: usize = 800;

/// Return the text of `value` in the general format with `precision` significant digits (`%.<precision>g`).
///
/// Behavior: the function rounds `value` to `precision` significant digits, ties to even on the exact binary value.
/// Let `x` be the decimal exponent of the rounded value. When `x < -4` or `x >= precision`, the text uses
/// exponent notation: the mantissa without trailing zeros, then `e`, the exponent sign, and at least two exponent
/// digits (`1.23457e+06`, `1e-05`, `1e+100`). Otherwise the text uses fixed notation with `precision - 1 - x`
/// decimals, and the function removes trailing zeros and a trailing decimal point (`0.333333`, `10`, `0.0001`).
/// Precision 0 counts as 1. NaN gives `nan`, the infinities give `inf` and `-inf`. A zero gives `0`, and a
/// negative zero gives `-0`.
///
/// Theory: this is the *general format* of the C standard. Rust's `{:e}` formatting rounds once and gives the
/// exponent `x` of the rounded value, so the notation choice uses the rounded value, as C requires. The fixed
/// notation then rounds the exact value again at `precision - 1 - x` decimals, which keeps the same digits.
/// Rust and C both round the exact binary value correctly, so the texts agree with C and with Python.
/// The precision is capped at 800 digits. Every finite `f64` needs at most 767 significant digits, so the cap
/// changes no text, and it avoids the panic of the Rust formatter above precision 65535.
///
/// Inputs: any `f64` and any `usize` precision. Progress records use 6 and 3.
/// Output: the formatted text. The function has no error and does not panic.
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
