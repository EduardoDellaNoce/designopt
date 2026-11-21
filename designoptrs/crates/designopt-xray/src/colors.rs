//! Convert the color text of a workbook cell to red, green, and blue channels, with the color rules of DesignOptPy.
//!
//! Behavior: `color_from_text` removes the surrounding white space and tries these rules in order. The first rule
//! that matches the text gives the color or the error.
//!
//! 1. Hexadecimal rule: an optional `#`, then a nonzero multiple of three hexadecimal digits in any letter case.
//!    Each channel takes one third of the digits. Its value is `int(digits, 16) / (16^width - 1)`, where `width`
//!    is the digit count of one channel. So `abc`, `bad`, `123456`, and `#123456789` are hexadecimal colors.
//! 2. Cycle rule: `C` followed by one or more ASCII digits selects color `n mod 10` of the default Matplotlib
//!    property cycle, the ten Tableau colors (`C0` is `#1f77b4`).
//! 3. `none` in any ASCII letter case is an input error, because it would draw nothing.
//! 4. Name rule: a name of the Matplotlib color table (1,163 names: CSS4 and base names, `tab:` names, and `xkcd:`
//!    names). The lookup is exact first. A text of more than one character is then looked up in lowercase, so long
//!    names ignore letter case. A one-character text must be one of the lowercase codes `b`, `c`, `g`, `k`, `m`,
//!    `r`, `w`, or `y`.
//! 5. `#` followed by four or eight hexadecimal digits (`#rgba`, `#rrggbbaa`): the red, green, and blue part.
//!    The opacity digits are ignored.
//! 6. Gray level: a decimal number text `v` in `[0, 1]` gives `(v, v, v)`.
//! 7. Any other text is an input error.
//!
//! Theory: DesignOptPy sends the text first to its own hexadecimal decoder and then to Matplotlib `to_rgb`. The
//! hexadecimal rule therefore runs before the cycle rule, and `C` is a hexadecimal digit. So a `C<n>` text whose
//! length is a multiple of three, such as `C13`, is a hexadecimal color, and `C3` is a cycle color. The name table
//! (`color_names`) holds the exact `f64` values of Matplotlib, so both readers give the same channels.
//!
//! Limits: DesignOptPy reads the active Matplotlib property cycle, so a changed Matplotlib style gives other `C<n>`
//! colors there. This reader always uses the default cycle. The gray level uses `f64::from_str`, which rejects
//! digit separators such as `0.2_5` and non-ASCII digits such as `١`. Python `float` accepts both.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::color_names::{COLOR_NAMES, DEFAULT_CYCLE};
use crate::{Result, XRayError};

/// The error text for the color `none`, shared with DesignOptPy.
pub(crate) const NONE_COLOR_MESSAGE: &str =
    "the color 'none' draws nothing; choose a visible color";

/// Convert one color text to red, green, and blue channels in `[0, 1]`.
///
/// Input: any text. Surrounding white space is removed first.
/// Output: the channels of the first matching rule of the module documentation, as exact `f64` values of
/// DesignOptPy: `byte / 255` for table names and `#` forms with two digits per channel, `digit / 15` for
/// `#rgba`, and the correctly rounded quotient of the hexadecimal rule.
/// Errors: `InvalidInput` with `NONE_COLOR_MESSAGE` for `none` in any ASCII letter case, and
/// `InvalidInput` that lists the accepted forms for a text that no rule accepts, a gray level outside `[0, 1]`,
/// NaN, or `#` with a digit count that no form uses, such as `#12345`.
pub(crate) fn color_from_text(text: &str) -> Result<[f64; 3]> {
    let text = text.trim();
    if let Some(color) = hexadecimal_color(text) {
        return Ok(color);
    }
    if let Some(digits) = text.strip_prefix('C')
        && !digits.is_empty()
        && digits.bytes().all(|byte| byte.is_ascii_digit())
    {
        // The remainder is computed digit by digit, so a long digit string cannot overflow.
        let index = digits.bytes().fold(0, |rest, digit| {
            (10 * rest + usize::from(digit - b'0')) % DEFAULT_CYCLE.len()
        });
        return Ok(DEFAULT_CYCLE[index]);
    }
    if text.eq_ignore_ascii_case("none") {
        return Err(XRayError::InvalidInput(NONE_COLOR_MESSAGE.into()));
    }
    if let Some(color) = named_color(text) {
        return Ok(color);
    }
    if text.chars().count() != 1
        && let Some(color) = named_color(&text.to_lowercase())
    {
        return Ok(color);
    }
    if let Some(digits) = text.strip_prefix('#')
        && matches!(digits.len(), 4 | 8)
        && digits.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        // The opacity digits come last and are ignored. `#rgba` divides one digit by 15, `#rrggbbaa` two by 255.
        let width = digits.len() / 4;
        let scale = f64::from(if width == 1 { 15_u8 } else { 255 });
        let channel = |index: usize| {
            let part = &digits[index * width..(index + 1) * width];
            f64::from(u8::from_str_radix(part, 16).expect("checked hexadecimal digits")) / scale
        };
        return Ok([channel(0), channel(1), channel(2)]);
    }
    if let Ok(value) = text.parse::<f64>()
        && (0.0..=1.0).contains(&value)
    {
        return Ok([value; 3]);
    }
    Err(XRayError::InvalidInput(
        "color requires a Matplotlib color name, a hexadecimal code, a gray level in [0, 1], or a numeric literal of three RGB components, such as [1 0 0]".into(),
    ))
}

/// Return the color of rule 1 of the module documentation, or `None` when the text has another form.
/// The text is an optional `#` and then a nonzero multiple of three ASCII hexadecimal digits.
fn hexadecimal_color(text: &str) -> Option<[f64; 3]> {
    let digits = text.strip_prefix('#').unwrap_or(text).as_bytes();
    if digits.is_empty()
        || !digits.len().is_multiple_of(3)
        || !digits.iter().all(u8::is_ascii_hexdigit)
    {
        return None;
    }
    let width = digits.len() / 3;
    Some([0, 1, 2].map(|index| hexadecimal_channel(&digits[index * width..(index + 1) * width])))
}

/// Return `v / (16^w - 1)` rounded to the nearest `f64`, where `v` is the value of the `w` hexadecimal `digits`.
///
/// Input: one or more ASCII hexadecimal digits. Output: a value in `[0, 1]`, equal to the correctly rounded
/// quotient that Python computes with `int(digits, 16) / (16**w - 1)`, for every digit count.
///
/// Theory: `v / (16^w - 1) = v 16^-w + v 16^-2w + ...`, so the base-16 expansion of the quotient repeats the digits
/// of `v` without end: `0.vvv...`. Its binary expansion therefore repeats the bits of the digits. The function
/// takes the 53 bits from the first one bit (fewer below the normal `f64` range) and rounds with the next bit.
/// A tie cannot occur: for `v > 0`, every period holds a one bit, so the bits after the rounding bit are never all
/// zero. Round to nearest then rounds up exactly when the next bit is one. All digits `f` give `0.111...`, which
/// rounds up to exactly 1. Long digit strings need no wide integers this way, and no step rounds twice.
fn hexadecimal_channel(digits: &[u8]) -> f64 {
    let nibble = |position: usize| {
        let digit = char::from(digits[position % digits.len()]);
        digit.to_digit(16).expect("checked hexadecimal digits")
    };
    // Bit `k`, counted from 1 after the binary point, of the repeating expansion.
    let bit = |k: usize| u64::from((nibble((k - 1) / 4) >> (3 - (k - 1) % 4)) & 1);
    let Some(first) = (1..=4 * digits.len()).find(|&k| bit(k) == 1) else {
        return 0.0;
    };
    // The last kept bit: 52 bits after the first one, but never beyond 2^-1074, the smallest subnormal `f64`.
    let last = (first + 52).min(1074);
    let mut mantissa = 0_u64;
    for k in first..=last {
        mantissa = (mantissa << 1) | bit(k);
    }
    mantissa += bit(last + 1);
    // `mantissa * 2^-last` is a representable `f64`, so every halving below is exact.
    let mut value = mantissa as f64;
    for _ in 0..last {
        value *= 0.5;
    }
    value
}

/// Return the color of an exact name of the Matplotlib color table, or `None` for another text.
fn named_color(name: &str) -> Option<[f64; 3]> {
    COLOR_NAMES
        .binary_search_by(|(entry, _)| (*entry).cmp(name))
        .ok()
        .map(|index| COLOR_NAMES[index].1)
}

#[cfg(test)]
#[path = "../tests/private/color_text_rules.rs"]
mod color_text_rules;
