// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded spreadsheet literals: the text of a configuration cell, such as `[1 2; 3 4]` or `{'mass','cost'}`.
//! The grammar reads data only and never evaluates an expression.
//!
//! Grammar: a number (decimal syntax with an `e` or `d` exponent, or `NaN`, `inf`, or `infinity` in any letter
//! case, with an optional sign), a Boolean (`true` or `false` in any letter case), quoted text (single or double
//! quotes; a doubled quote is one quote), a numeric matrix in brackets (spaces or commas between columns,
//! semicolons between rows), or a cell array in braces (top-level commas and semicolons; nested values keep
//! their shape). `[]` is a 0-by-0 matrix and `{}` an empty cell array. Other text stays text with its original
//! white space; white-space-only text is empty text.
//!
//! Limits: a decimal overflow gives a signed infinity, as floating-point parsing does. The numerical CSV reader
//! instead rejects an overflow ([`parse_optional_number`](crate::csv::parse_optional_number)). The writer cannot
//! keep an empty matrix shape other than 0-by-0, or NaN payload bits; use a [run archive](crate::archive) for
//! those. A raw blank cell and quoted empty text (`''`) give the same empty text; a caller that must tell them
//! apart checks the raw cell first.

use crate::{Result, invalid};
use ndarray::Array2;

/// A scalar, numeric matrix, or rectangular nested cell array.
#[derive(Clone, Debug, PartialEq)]
pub enum SpreadsheetValue {
    /// A double-precision number, including explicit nonfinite values.
    Number(f64),
    /// A logical scalar.
    Bool(bool),
    /// Literal text. Unrecognized input keeps its original white space.
    Text(String),
    /// A numeric matrix with one row per semicolon-separated row.
    Matrix(Array2<f64>),
    /// Rectangular rows of recursively parsed values. Empty braces produce no rows.
    Cells(Vec<Vec<SpreadsheetValue>>),
}

/// Work limits for one literal and all values nested in it, on parsing and on formatting.
#[derive(Clone, Debug)]
pub struct LiteralLimits {
    /// Maximum UTF-8 bytes of the literal text, including white space and delimiters. Must be positive.
    /// Default: 1000000.
    pub max_text_bytes: usize,
    /// Maximum nested cell depth. The root has depth 0. Values from 0 to 128 are valid. Default: 32.
    pub max_depth: usize,
    /// Maximum total count of scalars. A matrix counts each entry; an empty container counts 0. Must be positive.
    /// Default: 100000.
    pub max_elements: usize,
}

impl Default for LiteralLimits {
    /// Return the default of each field.
    fn default() -> Self {
        Self {
            max_text_bytes: 1_000_000,
            max_depth: 32,
            max_elements: 100_000,
        }
    }
}

/// Parse one literal with the grammar of the [module documentation](self).
///
/// # Errors
///
/// `InvalidInput` for invalid limits, text longer than `max_text_bytes`, a malformed matrix or cell array
/// (unmatched delimiters or quotes, an empty entry, a nonnumeric matrix entry, or unequal row widths), and more
/// nesting or scalars than the limits allow. With valid limits, text within `max_text_bytes` whose trimmed
/// form neither starts with `[` or `{` nor ends with `]` or `}` never fails.
///
/// # Examples
///
/// ```
/// use designopt_io::literals::{LiteralLimits, SpreadsheetValue, parse_spreadsheet_value};
///
/// let limits = LiteralLimits::default();
/// let SpreadsheetValue::Matrix(matrix) = parse_spreadsheet_value("[1 2; 3 4d1]", &limits)? else {
///     unreachable!()
/// };
/// assert_eq!(matrix[[1, 1]], 40.0);
/// let names = parse_spreadsheet_value("{'mass', 'it''s'}", &limits)?;
/// assert_eq!(
///     names,
///     SpreadsheetValue::Cells(vec![vec![
///         SpreadsheetValue::Text("mass".into()),
///         SpreadsheetValue::Text("it's".into()),
///     ]])
/// );
/// # Ok::<(), designopt_io::DesignOptError>(())
/// ```
pub fn parse_spreadsheet_value(text: &str, limits: &LiteralLimits) -> Result<SpreadsheetValue> {
    if limits.max_text_bytes == 0
        || limits.max_depth > 128
        || limits.max_elements == 0
        || text.len() > limits.max_text_bytes
    {
        return Err(invalid(
            "spreadsheet literal limits are invalid or text exceeds its limit",
        ));
    }
    parse_value(text, 0, limits, &mut 0)
}

/// Format a value as a literal that [`parse_spreadsheet_value`] reads back with the same type and shape.
///
/// Text always uses single quotes with doubled inner quotes, also empty or numeric-looking text. NaN and the
/// infinities use the tokens `NaN`, `inf`, and `-inf`. The limits apply to the whole output text and the scalar
/// count.
///
/// # Errors
///
/// `InvalidInput` for invalid limits, an empty matrix shape other than 0-by-0, a cell array with unequal row
/// widths or a row of width 0, and output, nesting, or scalars beyond the limits.
pub fn format_spreadsheet_value(
    value: &SpreadsheetValue,
    limits: &LiteralLimits,
) -> Result<String> {
    if limits.max_text_bytes == 0 || limits.max_elements == 0 || limits.max_depth > 128 {
        return Err(invalid("spreadsheet literal limits are invalid"));
    }
    let mut output = String::new();
    format_value(value, 0, limits, &mut 0, &mut output)?;
    Ok(output)
}

/// Write one value with a shared scalar allowance and a bounded text buffer.
fn format_value(
    value: &SpreadsheetValue,
    depth: usize,
    limits: &LiteralLimits,
    used: &mut usize,
    output: &mut String,
) -> Result<()> {
    if depth > limits.max_depth {
        return Err(invalid("spreadsheet literal exceeds nesting limit"));
    }
    match value {
        SpreadsheetValue::Number(v) => {
            consume(used, limits)?;
            append(output, &v.to_string(), limits)?;
        }
        SpreadsheetValue::Bool(v) => {
            consume(used, limits)?;
            append(output, if *v { "true" } else { "false" }, limits)?;
        }
        SpreadsheetValue::Text(text) => {
            consume(used, limits)?;
            if text.len() > limits.max_text_bytes {
                return Err(invalid("spreadsheet text exceeds byte limit"));
            }
            append(output, "'", limits)?;
            for piece in text.split_inclusive('\'') {
                append(output, piece, limits)?;
                if piece.ends_with('\'') {
                    append(output, "'", limits)?;
                }
            }
            append(output, "'", limits)?;
        }
        SpreadsheetValue::Matrix(matrix) => {
            if matrix.nrows() == 0 && matrix.ncols() != 0
                || matrix.ncols() == 0 && matrix.nrows() != 0
            {
                return Err(invalid(
                    "literal syntax cannot retain a non-0x0 empty matrix shape",
                ));
            }
            append(output, "[", limits)?;
            for (i, row) in matrix.rows().into_iter().enumerate() {
                if i > 0 {
                    append(output, ";", limits)?;
                }
                for (j, &v) in row.iter().enumerate() {
                    if j > 0 {
                        append(output, " ", limits)?;
                    }
                    consume(used, limits)?;
                    append(output, &v.to_string(), limits)?;
                }
            }
            append(output, "]", limits)?;
        }
        SpreadsheetValue::Cells(rows) => {
            if rows.len() > limits.max_text_bytes {
                return Err(invalid("cell literal container count exceeds text bound"));
            }
            let width = rows.first().map_or(0, Vec::len);
            if rows.iter().any(|r| r.len() != width) || !rows.is_empty() && width == 0 {
                return Err(invalid("cell literal rows must have equal positive widths"));
            }
            append(output, "{", limits)?;
            for (i, row) in rows.iter().enumerate() {
                if i > 0 {
                    append(output, ";", limits)?;
                }
                for (j, v) in row.iter().enumerate() {
                    if j > 0 {
                        append(output, ",", limits)?;
                    }
                    format_value(v, depth + 1, limits, used, output)?;
                }
            }
            append(output, "}", limits)?;
        }
    }
    Ok(())
}

/// Check complete output bytes before extending a literal buffer.
fn append(output: &mut String, text: &str, limits: &LiteralLimits) -> Result<()> {
    if output
        .len()
        .checked_add(text.len())
        .is_none_or(|n| n > limits.max_text_bytes)
    {
        return Err(invalid("formatted spreadsheet literal exceeds byte limit"));
    }
    output.push_str(text);
    Ok(())
}

/// Read one value and share the scalar budget with its descendants.
fn parse_value(
    raw: &str,
    depth: usize,
    limits: &LiteralLimits,
    used: &mut usize,
) -> Result<SpreadsheetValue> {
    if depth > limits.max_depth {
        return Err(invalid("spreadsheet literal exceeds nesting limit"));
    }
    let text = raw.trim();
    if text.starts_with('[') || text.ends_with(']') {
        let inside = text
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| invalid("numeric literal has unmatched brackets"))?;
        if inside.trim().is_empty() {
            return Ok(SpreadsheetValue::Matrix(Array2::zeros((0, 0))));
        }
        let mut values = Vec::new();
        let mut width = None;
        let mut rows = 0;
        for row in inside.split(';') {
            let row = row.trim();
            if row.is_empty() || row.split(',').any(|field| field.trim().is_empty()) {
                return Err(invalid(
                    "numeric literal contains an empty row or comma field",
                ));
            }
            let mut count = 0;
            for token in row
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
            {
                let value = numeric_token(token)
                    .ok_or_else(|| invalid("matrix entry is not a numeric literal"))?;
                consume(used, limits)?;
                values.push(value);
                count += 1;
            }
            if width.is_some_and(|n| n != count) {
                return Err(invalid("numeric literal rows have unequal widths"));
            }
            width = Some(count);
            rows += 1;
        }
        return Array2::from_shape_vec((rows, width.unwrap_or(0)), values)
            .map(SpreadsheetValue::Matrix)
            .map_err(|e| invalid(e.to_string()));
    }
    if text.starts_with('{') || text.ends_with('}') {
        let inside = text
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
            .ok_or_else(|| invalid("cell literal has unmatched braces"))?;
        if inside.trim().is_empty() {
            return Ok(SpreadsheetValue::Cells(Vec::new()));
        }
        let mut rows = Vec::new();
        let mut width = None;
        for row in split_top_level(inside, b';')? {
            let mut values = Vec::new();
            for field in split_top_level(row, b',')? {
                if field.trim().is_empty() {
                    return Err(invalid("cell literal has an empty entry; use []"));
                }
                values.push(parse_value(field, depth + 1, limits, used)?);
            }
            if width.is_some_and(|n| n != values.len()) {
                return Err(invalid("cell literal rows have unequal widths"));
            }
            width = Some(values.len());
            rows.push(values);
        }
        return Ok(SpreadsheetValue::Cells(rows));
    }
    consume(used, limits)?;
    if text.is_empty() {
        return Ok(SpreadsheetValue::Text(String::new()));
    }
    if text.eq_ignore_ascii_case("true") {
        return Ok(SpreadsheetValue::Bool(true));
    }
    if text.eq_ignore_ascii_case("false") {
        return Ok(SpreadsheetValue::Bool(false));
    }
    if let Some(number) = numeric_token(text) {
        return Ok(SpreadsheetValue::Number(number));
    }
    if let Some(quote) = text
        .as_bytes()
        .first()
        .copied()
        .filter(|b| *b == b'\'' || *b == b'"')
    {
        let bytes = text.as_bytes();
        if bytes.len() >= 2 && bytes.last() == Some(&quote) {
            let mut i = 1;
            while i < bytes.len() - 1 {
                if bytes[i] == quote {
                    if i + 1 >= bytes.len() - 1 || bytes[i + 1] != quote {
                        break;
                    }
                    i += 1;
                }
                i += 1;
            }
            if i == bytes.len() - 1 {
                let quote = quote as char;
                return Ok(SpreadsheetValue::Text(
                    text[1..text.len() - 1].replace(&format!("{quote}{quote}"), &quote.to_string()),
                ));
            }
        }
    }
    Ok(SpreadsheetValue::Text(raw.into()))
}

/// Count one scalar before retaining it. Empty containers do not consume this budget.
fn consume(used: &mut usize, limits: &LiteralLimits) -> Result<()> {
    if *used >= limits.max_elements {
        return Err(invalid("spreadsheet literal exceeds scalar element limit"));
    }
    *used += 1;
    Ok(())
}

/// Recognize a complete decimal token. Operators, names, and executable expressions are rejected.
pub(crate) fn numeric_token(text: &str) -> Option<f64> {
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    if unsigned.eq_ignore_ascii_case("nan") {
        return Some(f64::NAN.copysign(if text.starts_with('-') { -1.0 } else { 1.0 }));
    }
    if unsigned.eq_ignore_ascii_case("inf") || unsigned.eq_ignore_ascii_case("infinity") {
        return Some(if text.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    let bytes = unsigned.as_bytes();
    let mut i = 0;
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        digits += 1;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            digits += 1;
            i += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E' | b'd' | b'D') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return None;
        }
    }
    if i != bytes.len() {
        return None;
    }
    text.replace(['d', 'D'], "e").parse().ok()
}

/// Split at delimiters outside quotes and containers, rejecting mismatched nesting.
fn split_top_level(text: &str, delimiter: u8) -> Result<Vec<&str>> {
    let bytes = text.as_bytes();
    let mut stack = Vec::new();
    let mut quote = None;
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == q {
                if bytes.get(i + 1) == Some(&q) {
                    i += 2;
                    continue;
                }
                quote = None;
            }
        } else {
            match b {
                b'\'' | b'"' => quote = Some(b),
                b'[' | b'{' => stack.push(b),
                b']' | b'}' => {
                    if stack.pop() != Some(if b == b']' { b'[' } else { b'{' }) {
                        return Err(invalid("cell literal contains mismatched delimiters"));
                    }
                }
                b if b == delimiter && stack.is_empty() => {
                    parts.push(&text[start..i]);
                    start = i + 1;
                }
                _ => (),
            }
        }
        i += 1;
    }
    if quote.is_some() || !stack.is_empty() {
        return Err(invalid(
            "cell literal contains unbalanced quotes or delimiters",
        ));
    }
    parts.push(&text[start..]);
    Ok(parts)
}
