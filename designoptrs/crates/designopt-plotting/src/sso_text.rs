// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Number text of the SSO run-history views: three significant digits, shares, and time units.

use designopt_core::format_general;

/// Return the rounding of `value` to three significant digits, or `None` for a nonfinite value.
/// The rounding uses the exact binary value, ties to even (`1245` gives `1240`).
pub(crate) fn rounded(value: f64) -> Option<f64> {
    value
        .is_finite()
        .then(|| format!("{value:.2e}").parse::<f64>().ok())
        .flatten()
}

/// Return the four-digit text of `value` when the four-digit rule applies, else `None`.
///
/// The rule applies when `|value| < 10 000` and the three-digit rounding `r` has `|r| >= 1000`.
/// The text is then `r` without decimals (`1230`, `1000` for 999.7), never e notation. The general
/// format `%.3g` switches to e notation as soon as `r` reaches 1000, also for 999.5, so the rule
/// tests `r`, not the value. `r` is a multiple of 10 that an `f64` holds exactly, so the text adds
/// no rounding error; its trailing zeros are place holders.
fn four_digits(value: f64) -> Option<String> {
    let r = rounded(value)?;
    (value.abs() < 1e4 && r.abs() >= 1e3).then(|| format!("{r:.0}"))
}

/// Return the two-decimal mantissa text and the decimal exponent of the three-digit rounding of a
/// finite nonzero `value`, as Rust writes `{:.2e}`: for example `("1.23", -5)`.
pub(crate) fn mantissa_exponent(value: f64) -> (String, i32) {
    let text = format!("{value:.2e}");
    let (mantissa, exponent) = text
        .split_once('e')
        .expect("Rust exponent formatting always writes an exponent");
    (
        mantissa.to_string(),
        exponent
            .parse()
            .expect("Rust exponent formatting writes a decimal integer exponent"),
    )
}

/// Return a duration text with three significant digits that keeps trailing zeros.
///
/// Input: a finite `f64` in the unit of the view; a nonfinite value gives `nan` or `inf`. Output:
/// text such as `0.970`, `4.25`, `195`, `0.00` for zero, and the four-digit text (see
/// [`four_digits`]) from 1000 to below 10 000. From 10 000 on, and for `0 < |r| < 1e-4`, the text
/// is e notation with a two-decimal mantissa, a sign, and at least two exponent digits
/// (`1.23e+04`, `5.00e-05`).
pub(crate) fn three_digits(value: f64) -> String {
    if !value.is_finite() {
        return format_general(value, 3);
    }
    if let Some(text) = four_digits(value) {
        return text;
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.00".into()
        } else {
            "0.00".into()
        };
    }
    let (mantissa, exponent) = mantissa_exponent(value);
    if (-4..3).contains(&exponent) {
        let decimals = (2 - exponent) as usize;
        let text = format!("{value:.decimals$}");
        text.trim_end_matches('.').to_string()
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
    }
}

/// Return a number with three significant digits without e notation: the plain form for zero and
/// `0.001 <= |value| < 10 000`, otherwise a mantissa with two decimals and a power of ten.
///
/// Input: a finite `f64`. Output: `0.466`, `2`, or `999` (trailing zeros dropped), `1230` and
/// `1000` (for 999.5) by the four-digit rule, and `2.37 × 10^-5` or `1.23 × 10^4` outside the plain
/// range. The figures draw `10^-5` as a superscript through `label_markup`.
pub(crate) fn math_number(value: f64) -> String {
    math_number_digits(value, 3)
}

/// Return [`math_number`] with `digits` significant digits (at least three).
///
/// A plain value whose rounding reaches `10^digits` is written as that whole number, never in e
/// notation, as the four-digit rule does for three digits.
pub(crate) fn math_number_digits(value: f64, digits: usize) -> String {
    if !value.is_finite() {
        return format_general(value, 3);
    }
    let digits = digits.max(3);
    let scientific = format!("{value:.*e}", digits - 1);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("Rust exponent formatting always writes an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("Rust exponent formatting writes a decimal integer exponent");
    if value == 0.0 || (1e-3..1e4).contains(&value.abs()) {
        // `digits` is at most a few dozen here, so the conversion to `i32` is exact.
        if exponent >= digits as i32 {
            let rounded: f64 = scientific
                .parse()
                .expect("Rust exponent formatting writes a valid float");
            return format!("{rounded:.0}");
        }
        return format_general(value, digits);
    }
    format!("{mantissa} × 10^{exponent}")
}

/// Return the [`math_number`] texts of two unequal finite values, with three significant digits
/// or with the fewest more digits (at most 17, which tell any two `f64` values apart) at which the
/// texts differ. A caption then never shows two unequal values as one number.
pub(crate) fn distinct_math_numbers(first: f64, second: f64) -> (String, String) {
    (3..=17)
        .map(|digits| {
            (
                math_number_digits(first, digits),
                math_number_digits(second, digits),
            )
        })
        .find(|(a, b)| a != b)
        .unwrap_or_else(|| {
            (
                math_number_digits(first, 17),
                math_number_digits(second, 17),
            )
        })
}

/// Return the caption number of the comparison views: three significant digits with trailing
/// zeros for zero and `0.001 <= |value| < 10 000`, else a power of ten; `nan` when not finite.
///
/// Input: any `f64`.
/// Output: `2.00`, `0.00`, `0.466`, `1230` and `1000` (for 999.7) by the four-digit rule,
/// `1.23 × 10^4` and `2.37 × 10^-5` outside the plain range, and `nan` for a nonfinite value.
pub(crate) fn number(value: f64) -> String {
    if !value.is_finite() {
        return "nan".into();
    }
    if let Some(text) = four_digits(value) {
        return text;
    }
    if value == 0.0 || (1e-3..1e4).contains(&value.abs()) {
        return three_digits(value);
    }
    let (mantissa, exponent) = mantissa_exponent(value);
    format!("{mantissa} × 10^{exponent}")
}

/// Return a share of the run time in percent, written alike in every timing view.
///
/// Input: a share in percent, at least 0.
/// Output: `0 %` for a share of zero or less, `<0.01 %` below 0.005, otherwise three significant
/// digits with at most two decimals (`96.8 %`, `2.78 %`, `0.45 %`), so a share such as 1.98 %
/// stays below a 2 % threshold.
pub(crate) fn percent_text(share: f64) -> String {
    if share.is_nan() || share <= 0.0 {
        return "0 %".into();
    }
    if share < 0.005 {
        return "<0.01 %".into();
    }
    let decimals = (2 - share.log10().floor() as i64).clamp(0, 2) as usize;
    format!("{share:.decimals$} %")
}

/// Return the display factor and unit for durations up to `longest` seconds.
///
/// Input: the largest duration of the view in seconds; any `f64`.
/// Output: `(1e6, "µs")` for `0 < longest < 1e-3`, `(1000, "ms")` below 1 s, `(1/60, "min")` from
/// 120 s on, and `(1, "s")` otherwise, including zero and nonfinite values.
pub(crate) fn time_unit(longest: f64) -> (f64, &'static str) {
    if longest.is_finite() && longest > 0.0 && longest < 1e-3 {
        (1e6, "µs")
    } else if longest.is_finite() && longest > 0.0 && longest < 1.0 {
        (1000.0, "ms")
    } else if longest.is_finite() && longest >= 120.0 {
        (1.0 / 60.0, "min")
    } else {
        (1.0, "s")
    }
}

/// Return a finite count, rounded to a whole number with ties to even, with thousands separators,
/// such as `1,200`.
pub(crate) fn thousands(value: f64) -> String {
    let rounded = value.round_ties_even();
    let digits = format!("{:.0}", rounded.abs());
    let mut text = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            text.push(',');
        }
        text.push(digit);
    }
    if rounded < 0.0 {
        format!("-{text}")
    } else {
        text
    }
}

/// Return the general-format text of any `f64`: six significant digits, trailing zeros removed,
/// such as `0.7` or `20`.
pub(crate) fn general(value: f64) -> String {
    format_general(value, 6)
}

#[cfg(test)]
#[path = "../tests/private/sso_number_text.rs"]
mod sso_number_text;
