//! Bounded comma-separated values (CSV) tables of text or of optional numbers.
//!
//! The parser follows the common CSV quoting rules: a quoted field can hold separators, line breaks, and
//! doubled quotes. There is no header inference; a header row is an ordinary record.
//!
//! A numerical table keeps a blank cell as `None`, distinct from NaN and from zero. NaN and the infinities are
//! explicit tokens (see [`parse_optional_number`]). Finite values round-trip through decimal text, but NaN
//! payload bits do not; use a [run archive](crate::archive) for bit-exact storage.

use crate::bounded_zip::read_bounded;
use crate::{Result, invalid, io_error};
use std::fmt::Write as _;
use std::io::{Read, Write};

/// Separator and resource bounds shared by the readers and writers of this module.
#[derive(Clone, Debug)]
pub struct CsvOptions {
    /// One ASCII separator byte. `"`, carriage return, line feed, and NUL are not allowed. Default: `b','`.
    pub delimiter: u8,
    /// Maximum encoded input or output length in bytes. Default: 16 MiB.
    pub max_bytes: usize,
    /// Maximum record count. A header row counts as an ordinary record. Default: 100000.
    pub max_rows: usize,
    /// Maximum number of fields per record. Default: 4096.
    pub max_columns: usize,
    /// Maximum decoded UTF-8 byte length of one field. Default: 128 KiB.
    pub max_field_bytes: usize,
}

impl Default for CsvOptions {
    /// Return the default of each field.
    fn default() -> Self {
        Self {
            delimiter: b',',
            max_bytes: 16 * 1024 * 1024,
            max_rows: 100_000,
            max_columns: 4096,
            max_field_bytes: 128 * 1024,
        }
    }
}

impl CsvOptions {
    /// Check that the options are usable.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a separator that is not allowed, a limit of 0, or `max_bytes` equal to `usize::MAX`.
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

/// Read delimited text into records of literal UTF-8 fields.
///
/// `rectangular` requires all records to have the same width; `false` accepts ragged records.
/// The reader skips blank lines, so a one-column table cannot hold an empty cell as an empty line.
/// The writers of this module quote a lone empty field (`""`), so their output keeps such a row.
///
/// # Errors
///
/// Invalid `options` (see [`CsvOptions::validate`]); `Io` when `reader` fails; and `InvalidInput` for input
/// longer than `max_bytes`, invalid CSV syntax or UTF-8, unequal widths when `rectangular` is true, or a record
/// beyond the row, column, or field limits. The first error in record order wins.
pub fn read_csv(
    reader: impl Read,
    options: &CsvOptions,
    rectangular: bool,
) -> Result<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    visit_records(reader, options, rectangular, |record| {
        rows.push(record.iter().map(str::to_owned).collect());
    })?;
    Ok(rows)
}

/// Parse bounded delimited text and pass each checked record, in order, to `visit`.
///
/// Check the options, the byte limit, CSV syntax, UTF-8, equal widths when `rectangular` is true, and the row,
/// column, and field limits. Return the first such error in record order. A record reaches `visit` only after
/// its checks pass. One record buffer is reused, so a visitor that parses fields needs no text copy per cell.
fn visit_records(
    reader: impl Read,
    options: &CsvOptions,
    rectangular: bool,
    mut visit: impl FnMut(&::csv::StringRecord),
) -> Result<()> {
    options.validate()?;
    let bytes = read_bounded(reader, options.max_bytes)?;
    let mut parser = ::csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(!rectangular)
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

/// Write records of literal UTF-8 fields with standard CSV quoting and a final line feed.
///
/// `rectangular` requires all records to have the same width; `false` accepts ragged records.
/// The writer encodes and checks the whole table in memory first, so an invalid table writes no byte to
/// `writer`.
///
/// # Errors
///
/// Invalid `options`; `InvalidInput` for more than `max_rows` records, a record with zero fields (CSV cannot
/// keep the row count of such a record), unequal widths when `rectangular` is true, a field or record beyond
/// the limits, or output longer than `max_bytes`; and `Io` when `writer` fails.
pub fn write_csv(
    mut writer: impl Write,
    rows: &[Vec<String>],
    options: &CsvOptions,
    rectangular: bool,
) -> Result<()> {
    options.validate()?;
    if rows.len() > options.max_rows {
        return Err(invalid("CSV record count exceeds its limit"));
    }
    let width = rows.first().map(Vec::len);
    let mut encoder = ::csv::WriterBuilder::new()
        .has_headers(false)
        .flexible(!rectangular)
        .delimiter(options.delimiter)
        .from_writer(Vec::new());
    let mut decoded_bytes = 0usize;
    for row in rows {
        if row.is_empty()
            || row.len() > options.max_columns
            || (rectangular && Some(row.len()) != width)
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

/// Parse one numerical CSV field. Surrounding white space is ignored, and blank text is `None`.
///
/// The text is a decimal number in the locale-independent syntax of Rust `f64` parsing, or one of the tokens
/// `NaN`, `nan`, `inf`, `+inf`, `Inf`, `+Inf`, `Infinity`, `+Infinity`, `-inf`, `-Inf`, and `-Infinity`.
///
/// # Errors
///
/// `InvalidInput` for other text, for another spelling of NaN or infinity, and for a decimal number that
/// overflows `f64`.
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

/// Read a rectangular numerical table. A blank field is `None`; every other field follows
/// [`parse_optional_number`].
///
/// # Errors
///
/// In this priority: the errors of [`read_csv`] with ragged records allowed, in record order, then
/// `InvalidInput` for unequal record widths, then the error of the first invalid field in row-major order.
///
/// # Examples
///
/// ```
/// use designopt_io::csv::{CsvOptions, read_numeric_csv};
///
/// let table = read_numeric_csv("1.5,,-inf\n".as_bytes(), &CsvOptions::default())?;
/// assert_eq!(table, vec![vec![Some(1.5), None, Some(f64::NEG_INFINITY)]]);
/// # Ok::<(), designopt_io::DesignOptError>(())
/// ```
pub fn read_numeric_csv(reader: impl Read, options: &CsvOptions) -> Result<Vec<Vec<Option<f64>>>> {
    let mut rows: Vec<Vec<Option<f64>>> = Vec::new();
    let mut width = None;
    let mut rectangular = true;
    let mut first_invalid_number = None;
    // Ragged records pass the parser, so that this check gives one error that names the rectangular rule.
    visit_records(reader, options, false, |record| {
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

/// Write a rectangular numerical table. `None` is a blank field, NaN is `NaN`, and the infinities are `+inf`
/// and `-inf`.
///
/// A finite value uses the Rust `Display` text, which reads back as the same `f64`. NaN payload bits are not
/// kept. An empty table is valid. The table is encoded and checked in memory first, so an invalid table writes
/// no byte to `writer`.
///
/// # Errors
///
/// Invalid `options`; `InvalidInput` for unequal row widths, zero columns (CSV cannot keep their row count),
/// more rows or columns than the limits allow, a field longer than `max_field_bytes`, or output longer than
/// `max_bytes`; and `Io` when `writer` fails.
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
