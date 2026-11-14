//! Bounded comma-separated value (CSV) tables and optional numerical cells.
//!
//! The CSV parser handles quoted separators, quoted newlines, and escaped quotes.
//! Numerical tables retain missing cells as `None`. Explicit NaN and infinity remain numerical values.

use crate::bounded_zip::read_bounded;
use crate::{Result, invalid, io_error};
use std::fmt::Write as _;
use std::io::{Read, Write};

/// Bounds and delimiter shared by delimited text readers and writers.
#[derive(Clone, Debug)]
pub struct CsvOptions {
    /// One ASCII separator. Quotes, line breaks, and NUL are not allowed.
    pub delimiter: u8,
    /// Maximum encoded input or output length.
    pub max_bytes: usize,
    /// Maximum record count. Header rows count as ordinary records.
    pub max_rows: usize,
    /// Maximum number of fields per record.
    pub max_columns: usize,
    /// Maximum decoded UTF-8 byte length of one field.
    pub max_field_bytes: usize,
    /// Require all records to have the same width.
    pub rectangular: bool,
}

impl Default for CsvOptions {
    /// Return comma separation, 16 MiB, 100000 records, 4096 fields, and 128 KiB per field.
    fn default() -> Self {
        Self {
            delimiter: b',',
            max_bytes: 16 * 1024 * 1024,
            max_rows: 100_000,
            max_columns: 4096,
            max_field_bytes: 128 * 1024,
            rectangular: true,
        }
    }
}

impl CsvOptions {
    /// Reject invalid separators, zero limits, and an unrepresentable byte sentinel.
    pub fn validate(&self) -> Result<()> {
        if !self.delimiter.is_ascii()
            || matches!(self.delimiter, 0 | b'"' | b'\r' | b'\n')
            || self.max_bytes == 0
            || self.max_bytes == usize::MAX
            || self.max_rows == 0
            || self.max_columns == 0
            || self.max_field_bytes == 0
        {
            return Err(invalid(
                "CSV options require an ASCII separator and positive finite limits",
            ));
        }
        Ok(())
    }
}

/// Read bounded delimited text into literal UTF-8 records, without header inference.
/// The reader skips blank lines, so a one-column table cannot hold an empty cell as an empty line.
/// Write such a table with `write_numeric_csv`, which quotes a lone empty field.
/// Return an error for invalid UTF-8, inconsistent widths, or configured resource-limit violations.
pub fn read_csv(reader: impl Read, options: &CsvOptions) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    visit_records(reader, options, |record| {
        rows.push(record.iter().map(str::to_owned).collect());
    })?;
    Ok(rows)
}

/// Parse bounded delimited text and pass each checked record, in order, to `visit`.
///
/// Check the options, the byte limit, CSV syntax, UTF-8, and the row, column, and field limits.
/// Return the first such error in record order. A record reaches `visit` only after its checks pass.
/// One record buffer is reused, so a visitor that parses fields needs no text copy per cell.
fn visit_records(
    reader: impl Read,
    options: &CsvOptions,
    mut visit: impl FnMut(&::csv::StringRecord),
) -> Result<()> {
    options.validate()?;
    let bytes = read_bounded(reader, options.max_bytes)?;
    let mut parser = ::csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(!options.rectangular)
        .delimiter(options.delimiter)
        .from_reader(bytes.as_slice());
    let mut record = ::csv::StringRecord::new();
    let mut count = 0usize;
    while parser
        .read_record(&mut record)
        .map_err(|e| invalid(format!("invalid CSV record: {e}")))?
    {
        if count >= options.max_rows
            || record.len() > options.max_columns
            || record
                .iter()
                .any(|field| field.len() > options.max_field_bytes)
        {
            return Err(invalid("CSV table exceeds its row, column, or field limit"));
        }
        count += 1;
        visit(&record);
    }
    Ok(())
}

/// Write literal UTF-8 records with standard CSV quoting and a final newline.
/// Validate and buffer output first, so invalid records do not partially overwrite the destination.
/// Reject zero-column records because their row count has no unambiguous CSV representation.
pub fn write_csv(mut writer: impl Write, rows: &[Vec<String>], options: &CsvOptions) -> Result<()> {
    options.validate()?;
    if rows.len() > options.max_rows {
        return Err(invalid("CSV record count exceeds its limit"));
    }
    let width = rows.first().map(Vec::len);
    let mut encoder = ::csv::WriterBuilder::new()
        .has_headers(false)
        .flexible(!options.rectangular)
        .delimiter(options.delimiter)
        .from_writer(Vec::new());
    let mut decoded_bytes = 0usize;
    for row in rows {
        if row.is_empty()
            || row.len() > options.max_columns
            || (options.rectangular && Some(row.len()) != width)
            || row
                .iter()
                .any(|field| field.len() > options.max_field_bytes)
        {
            return Err(invalid("CSV records violate width or field limits"));
        }
        for field in row {
            decoded_bytes = decoded_bytes
                .checked_add(field.len())
                .ok_or_else(|| invalid("CSV decoded length overflow"))?;
        }
        if decoded_bytes > options.max_bytes {
            return Err(invalid("CSV table exceeds its byte limit"));
        }
        encoder
            .write_record(row)
            .map_err(|e| io_error("encode CSV record", e))?;
        encoder.flush().map_err(|e| io_error("flush CSV data", e))?;
        if encoder.get_ref().len() > options.max_bytes {
            return Err(invalid("CSV output exceeds its byte limit"));
        }
    }
    let bytes = encoder
        .into_inner()
        .map_err(|e| io_error("finish CSV data", e))?;
    if bytes.len() > options.max_bytes {
        return Err(invalid("CSV output exceeds its byte limit"));
    }
    writer
        .write_all(&bytes)
        .map_err(|e| io_error("write CSV data", e))
}

/// Parse an optional real number. Blank text means missing. NaN and signed infinity are explicit values.
/// Ordinary numbers use Rust's locale-independent decimal parser. Other text returns an input error.
/// Reject decimal overflow. Infinity requires one of the explicitly supported infinity tokens.
pub fn parse_optional_number(text: &str) -> Result<Option<f64>> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    let number = match text {
        "NaN" | "nan" => f64::NAN,
        "+inf" | "inf" | "+Inf" | "Inf" | "Infinity" | "+Infinity" => f64::INFINITY,
        "-inf" | "-Inf" | "-Infinity" => f64::NEG_INFINITY,
        _ => {
            let value = text
                .parse::<f64>()
                .map_err(|_| invalid(format!("invalid numerical field: {text:?}")))?;
            if !value.is_finite() {
                return Err(invalid(
                    "decimal field overflows f64 or uses an unsupported nonfinite token",
                ));
            }
            value
        }
    };
    Ok(Some(number))
}

/// Read a rectangular numerical table. `None` retains an empty cell without changing it to zero or NaN.
/// All nonempty fields must parse as double-precision numbers, including explicit nonfinite tokens.
///
/// Errors keep this priority: CSV syntax and limits in record order, then a ragged table,
/// then the first invalid number in row-major order. Fields are parsed from the reused record,
/// so no text copy is made per cell. Parsing stops at the first invalid number.
pub fn read_numeric_csv(reader: impl Read, options: &CsvOptions) -> Result<Vec<Vec<Option<f64>>>> {
    let mut rows: Vec<Vec<Option<f64>>> = Vec::new();
    let mut width = None;
    let mut rectangular = true;
    let mut first_invalid_number = None;
    visit_records(reader, options, |record| {
        rectangular &= *width.get_or_insert(record.len()) == record.len();
        if !rectangular || first_invalid_number.is_some() {
            return;
        }
        let mut row = Vec::with_capacity(record.len());
        for field in record.iter() {
            match parse_optional_number(field) {
                Ok(value) => row.push(value),
                Err(error) => {
                    first_invalid_number = Some(error);
                    return;
                }
            }
        }
        rows.push(row);
    })?;
    if !rectangular {
        return Err(invalid("numerical CSV requires a rectangular table"));
    }
    match first_invalid_number {
        Some(error) => Err(error),
        None => Ok(rows),
    }
}

/// Write a rectangular optional numerical table. Missing cells are blank; nonfinite values use explicit tokens.
/// Finite values use round-trip decimal precision. This representation does not retain NaN payload bits.
/// An empty table is valid. Zero-column records are rejected because CSV cannot preserve their row count.
/// Each row is formatted into one reused text buffer, so no string is allocated per cell.
/// The field-length check of a row precedes its encoding, and the byte-limit check follows it.
pub fn write_numeric_csv(
    mut writer: impl Write,
    rows: &[Vec<Option<f64>>],
    options: &CsvOptions,
) -> Result<()> {
    options.validate()?;
    let width = rows.first().map(Vec::len);
    if rows.len() > options.max_rows
        || width.is_some_and(|value| value == 0 || value > options.max_columns)
        || rows.iter().any(|row| Some(row.len()) != width)
    {
        return Err(invalid("numerical CSV requires a rectangular table"));
    }
    let mut encoder = ::csv::WriterBuilder::new()
        .has_headers(false)
        .delimiter(options.delimiter)
        .from_writer(Vec::new());
    // `text` holds the formatted fields of one row. `ends[i]` is the end offset of field `i`.
    let mut text = String::new();
    let mut ends = Vec::with_capacity(width.unwrap_or(0));
    for row in rows {
        text.clear();
        ends.clear();
        for value in row {
            match value {
                None => {}
                Some(number) if number.is_nan() => text.push_str("NaN"),
                Some(number) if *number == f64::INFINITY => text.push_str("+inf"),
                Some(number) if *number == f64::NEG_INFINITY => text.push_str("-inf"),
                Some(number) => write!(text, "{number}")
                    .map_err(|e| io_error("format numerical CSV field", e))?,
            }
            ends.push(text.len());
        }
        let field_starts = std::iter::once(0).chain(ends.iter().copied());
        if field_starts
            .clone()
            .zip(&ends)
            .any(|(start, &end)| end - start > options.max_field_bytes)
        {
            return Err(invalid("numerical CSV field exceeds its byte limit"));
        }
        // Writing each field and then an empty record gives the bytes of one `write_record` call.
        for (start, &end) in field_starts.zip(&ends) {
            encoder
                .write_field(&text[start..end])
                .map_err(|e| io_error("encode numerical CSV record", e))?;
        }
        encoder
            .write_record(None::<&[u8]>)
            .map_err(|e| io_error("encode numerical CSV record", e))?;
        encoder
            .flush()
            .map_err(|e| io_error("flush numerical CSV data", e))?;
        if encoder.get_ref().len() > options.max_bytes {
            return Err(invalid("numerical CSV output exceeds its byte limit"));
        }
    }
    let bytes = encoder
        .into_inner()
        .map_err(|e| io_error("finish numerical CSV data", e))?;
    writer
        .write_all(&bytes)
        .map_err(|e| io_error("write numerical CSV data", e))
}
