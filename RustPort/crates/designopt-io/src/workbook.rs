//! Bounded native XLSX cell tables.
//!
//! Read numbers, text, Booleans, errors, and dates without evaluating formulas.
//! A formula cell exposes its saved result. Formatting, macros, links, and formulas are not retained.
//! Rows and columns use zero-based positions. Trailing blank rows and columns are omitted on reading.
//! Reserved text markers preserve nonfinite numbers and typed dates/errors when this crate writes them.

use crate::bounded_zip::{ZipLimits, checked_zip, read_bounded};
use crate::{Result, invalid, io_error};
use calamine::{DataRef, Reader, ReaderRef, Xlsx};
use quick_xml::events::Event;
use std::collections::BTreeSet;
use std::io::Cursor;
use std::path::Path;

const MARKER: &str = "__designopt_io_v1__:";

/// A workbook cell value. Empty is distinct from zero, false, empty text, and NaN.
#[derive(Clone, Debug, PartialEq)]
pub enum CellValue {
    /// A missing cell.
    Empty,
    /// A double-precision value, including NaN and signed infinity.
    Number(f64),
    /// Literal UTF-8 text. Text is never interpreted as a formula by the writer.
    Text(String),
    /// A Boolean value.
    Bool(bool),
    /// An Excel error represented as text, such as `#DIV/0!`.
    Error(String),
    /// A date/time representation supplied by the reader, retained as typed text on writing.
    DateTime(String),
}

/// A named sheet. Each nested vector is one row, starting at column zero.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// A unique Excel sheet name.
    pub name: String,
    /// A possibly ragged cell grid. Missing tail cells are blank.
    pub rows: Vec<Vec<CellValue>>,
}

/// An ordered collection of workbook sheets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkbookData {
    /// Sheet order is preserved.
    pub sheets: Vec<Sheet>,
}

/// Resource bounds for native workbook parsing and generation.
#[derive(Clone, Debug)]
pub struct WorkbookLimits {
    /// ZIP container and expanded byte limits.
    pub zip: ZipLimits,
    /// Maximum number of sheets.
    pub max_sheets: usize,
    /// Maximum row count per sheet, measured from row zero.
    pub max_rows: usize,
    /// Maximum column count per sheet, measured from column zero.
    pub max_columns: usize,
    /// Maximum sum of dense sheet bounding rectangles, including blank cells.
    pub max_cells: usize,
    /// Maximum UTF-8 byte length of one text cell.
    pub max_text_bytes: usize,
    /// Decode this crate's reserved typed text markers. Disable for literal external text.
    pub decode_markers: bool,
}

impl Default for WorkbookLimits {
    /// Return 64 sheets, 100000 rows, 4096 columns, two million cells, and 128 KiB text per cell.
    /// ZIP limits use 64 MiB input, 64 MiB per entry, 128 MiB expanded total, and 256 entries.
    fn default() -> Self {
        Self {
            zip: ZipLimits::default(),
            max_sheets: 64,
            max_rows: 100_000,
            max_columns: 4096,
            max_cells: 2_000_000,
            max_text_bytes: 128 * 1024,
            decode_markers: true,
        }
    }
}

impl WorkbookLimits {
    /// Reject zero bounds and row/column bounds above Excel's fixed grid limits.
    pub fn validate(&self) -> Result<()> {
        self.zip.validate()?;
        if self.max_sheets == 0
            || self.max_rows == 0
            || self.max_rows > 1_048_576
            || self.max_columns == 0
            || self.max_columns > 16_384
            || self.max_cells == 0
            || self.max_text_bytes == 0
        {
            return Err(invalid(
                "workbook limits must be positive and fit the Excel grid",
            ));
        }
        Ok(())
    }
}

/// Parse one Excel cell reference into a one-based `(row, column)` bound.
/// Absolute reference markers are accepted. Invalid references and arithmetic overflow are rejected.
fn cell_bound(reference: &[u8]) -> Result<(usize, usize)> {
    let mut column = 0usize;
    let mut row = 0usize;
    let mut saw_digit = false;
    let mut letters = 0;
    for &byte in reference {
        if byte == b'$' {
            continue;
        }
        if byte.is_ascii_alphabetic() && !saw_digit {
            letters += 1;
            column = column
                .checked_mul(26)
                .and_then(|n| n.checked_add((byte.to_ascii_uppercase() - b'A' + 1) as usize))
                .ok_or_else(|| invalid("workbook column reference overflow"))?;
        } else if byte.is_ascii_digit() {
            saw_digit = true;
            row = row
                .checked_mul(10)
                .and_then(|n| n.checked_add((byte - b'0') as usize))
                .ok_or_else(|| invalid("workbook row reference overflow"))?;
        } else {
            return Err(invalid("invalid workbook cell reference"));
        }
    }
    if letters == 0 || row == 0 || column == 0 {
        return Err(invalid("invalid workbook cell reference"));
    }
    Ok((row, column))
}

/// Scan expanded worksheet XML before calamine can allocate its dense cell rectangle.
/// Return the bounding rectangle size. Cell and dimension references must fit the configured limits.
fn inspect_sheet_xml(bytes: &[u8], limits: &WorkbookLimits) -> Result<usize> {
    let mut reader = quick_xml::Reader::from_reader(bytes);
    let mut max_row = 0usize;
    let mut max_col = 0usize;
    let mut current_row = 0usize;
    let mut current_col = 0usize;
    let mut cell_count = 0usize;
    let mut string_count = 0usize;
    loop {
        match reader
            .read_event()
            .map_err(|e| invalid(format!("invalid worksheet XML: {e}")))?
        {
            Event::Start(tag) | Event::Empty(tag) => {
                let name = tag.local_name();
                if name.as_ref() == b"sst" {
                    for attr in tag.attributes() {
                        let attr = attr.map_err(|e| {
                            invalid(format!("invalid shared string attribute: {e}"))
                        })?;
                        if attr.key.local_name().as_ref() == b"uniqueCount" {
                            let text = std::str::from_utf8(&attr.value)
                                .map_err(|_| invalid("invalid shared string count"))?;
                            let count = text
                                .parse::<usize>()
                                .map_err(|_| invalid("invalid shared string count"))?;
                            if count > limits.max_cells {
                                return Err(invalid("shared string count exceeds workbook limits"));
                            }
                        }
                    }
                }
                if name.as_ref() == b"si" {
                    string_count = string_count
                        .checked_add(1)
                        .ok_or_else(|| invalid("shared string count overflow"))?;
                    if string_count > limits.max_cells {
                        return Err(invalid("shared string count exceeds workbook limits"));
                    }
                }
                if name.as_ref() == b"row" {
                    for attr in tag.attributes() {
                        let attr =
                            attr.map_err(|e| invalid(format!("invalid row attribute: {e}")))?;
                        if attr.key.local_name().as_ref() == b"r" {
                            let text = std::str::from_utf8(&attr.value)
                                .map_err(|_| invalid("invalid workbook row index"))?;
                            let row = text
                                .parse::<usize>()
                                .map_err(|_| invalid("invalid workbook row index"))?;
                            if row == 0 || row > limits.max_rows {
                                return Err(invalid("workbook row index exceeds its limit"));
                            }
                            current_row = row - 1;
                        }
                    }
                }
                let mut explicit_cell = false;
                if name.as_ref() == b"dimension" || name.as_ref() == b"c" {
                    for attr in tag.attributes() {
                        let attr =
                            attr.map_err(|e| invalid(format!("invalid worksheet attribute: {e}")))?;
                        if (name.as_ref() == b"dimension"
                            && attr.key.local_name().as_ref() == b"ref")
                            || (name.as_ref() == b"c" && attr.key.local_name().as_ref() == b"r")
                        {
                            for endpoint in attr.value.split(|byte| *byte == b':') {
                                let (row, column) = cell_bound(endpoint)?;
                                max_row = max_row.max(row);
                                max_col = max_col.max(column);
                                if name.as_ref() == b"c" {
                                    current_col = column - 1;
                                    explicit_cell = true;
                                }
                            }
                        }
                    }
                }
                if name.as_ref() == b"c" {
                    cell_count = cell_count
                        .checked_add(1)
                        .ok_or_else(|| invalid("worksheet cell count overflow"))?;
                    if cell_count > limits.max_cells {
                        return Err(invalid("worksheet cell count exceeds its limit"));
                    }
                    if !explicit_cell {
                        max_row = max_row.max(current_row + 1);
                        max_col = max_col.max(current_col + 1);
                    }
                    current_col = current_col
                        .checked_add(1)
                        .ok_or_else(|| invalid("worksheet column count overflow"))?;
                }
            }
            Event::End(tag) if tag.local_name().as_ref() == b"row" => {
                current_row = current_row
                    .checked_add(1)
                    .ok_or_else(|| invalid("worksheet row count overflow"))?;
                current_col = 0;
                if current_row > limits.max_rows {
                    return Err(invalid("worksheet row count exceeds its limit"));
                }
            }
            Event::Eof => break,
            Event::DocType(_) => return Err(invalid("worksheet document types are not accepted")),
            _ => {}
        }
        if max_row > limits.max_rows
            || max_col > limits.max_columns
            || max_row
                .checked_mul(max_col)
                .is_none_or(|size| size > limits.max_cells)
        {
            return Err(invalid("worksheet dimensions exceed workbook limits"));
        }
    }
    max_row
        .checked_mul(max_col)
        .ok_or_else(|| invalid("worksheet dimensions overflow"))
}

/// Preflight every ZIP entry with a bounded expansion, then check sheet dimensions.
/// This prevents compressed data and sparse cells from bypassing the caller's resource bounds.
fn preflight(bytes: &[u8], limits: &WorkbookLimits) -> Result<()> {
    let mut zip = checked_zip(bytes, &limits.zip)?;
    let mut expanded = 0usize;
    let mut cells = 0usize;
    let mut sheets = 0usize;
    for index in 0..zip.len() {
        let entry = zip
            .by_index(index)
            .map_err(|e| io_error("read XLSX ZIP entry", e))?;
        let name = entry
            .name()
            .map_err(|e| io_error("decode XLSX entry name", e))?;
        let is_sheet = name.starts_with("xl/worksheets/") && name.ends_with(".xml");
        let is_xml = name.ends_with(".xml") || name.ends_with(".rels");
        let declared =
            usize::try_from(entry.size()).map_err(|_| invalid("XLSX entry length overflow"))?;
        let data = read_bounded(entry, limits.zip.max_entry_bytes)?;
        if data.len() != declared {
            return Err(invalid(
                "XLSX entry length differs from its ZIP declaration",
            ));
        }
        expanded = expanded
            .checked_add(data.len())
            .ok_or_else(|| invalid("expanded workbook length overflow"))?;
        if expanded > limits.zip.max_total_bytes {
            return Err(invalid("expanded workbook exceeds its byte limit"));
        }
        if is_sheet {
            sheets += 1;
        }
        if is_xml {
            cells = cells
                .checked_add(inspect_sheet_xml(&data, limits)?)
                .ok_or_else(|| invalid("workbook cell count overflow"))?;
            if sheets > limits.max_sheets || cells > limits.max_cells {
                return Err(invalid("workbook sheet or cell count exceeds its limit"));
            }
        }
    }
    Ok(())
}

/// Decode an escaped typed cell marker, or retain ordinary text literally.
/// Unknown marker tags are rejected when marker decoding is enabled.
fn decode_text(text: String, limits: &WorkbookLimits) -> Result<CellValue> {
    if text.len() > limits.max_text_bytes {
        return Err(invalid("workbook text exceeds its byte limit"));
    }
    if !limits.decode_markers {
        return Ok(CellValue::Text(text));
    }
    let Some(tagged) = text.strip_prefix(MARKER) else {
        return Ok(CellValue::Text(text));
    };
    Ok(match tagged {
        "nan" => CellValue::Number(f64::NAN),
        "+inf" => CellValue::Number(f64::INFINITY),
        "-inf" => CellValue::Number(f64::NEG_INFINITY),
        value if value.starts_with("text:") => CellValue::Text(value[5..].to_owned()),
        value if value.starts_with("error:") => CellValue::Error(value[6..].to_owned()),
        value if value.starts_with("datetime:") => CellValue::DateTime(value[9..].to_owned()),
        _ => return Err(invalid("unknown DesignOpt workbook cell marker")),
    })
}

/// Read a bounded XLSX file into native typed cells, preserving leading blank positions.
/// Formula cells return cached results. No formula, macro, or external link is executed.
pub fn read_xlsx(path: impl AsRef<Path>, limits: &WorkbookLimits) -> Result<WorkbookData> {
    read_xlsx_without_sheets(path, limits, &[])
}

/// Read a bounded XLSX file like `read_xlsx`, but leave the sheets named in `skip` unread.
/// A skipped sheet is absent from the result and its cells are neither decoded nor counted against the
/// per-sheet dimension, total cell, or retained-text limits. Names match exactly.
/// The file-level ZIP preflight still inspects every worksheet entry, so the byte limits and the
/// cell count of the preflight still apply to the whole file. That preflight is the security bound.
pub fn read_xlsx_without_sheets(
    path: impl AsRef<Path>,
    limits: &WorkbookLimits,
    skip: &[&str],
) -> Result<WorkbookData> {
    limits.validate()?;
    let file = std::fs::File::open(path).map_err(|e| io_error("open XLSX workbook", e))?;
    let bytes = read_bounded(file, limits.zip.max_file_bytes)?;
    preflight(&bytes, limits)?;
    let mut workbook =
        Xlsx::new(Cursor::new(bytes)).map_err(|e| io_error("parse XLSX workbook", e))?;
    let names = workbook.sheet_names().to_vec();
    if names.len() > limits.max_sheets {
        return Err(invalid("workbook sheet count exceeds its limit"));
    }
    let mut sheets = Vec::with_capacity(names.len());
    let mut total = 0usize;
    let mut total_text = 0usize;
    for name in names {
        if skip.contains(&name.as_str()) {
            continue;
        }
        let range = workbook
            .worksheet_range_ref(&name)
            .map_err(|e| io_error("read XLSX sheet", e))?;
        let mut rows = Vec::new();
        if let Some((last_row, last_col)) = range.end() {
            let height = last_row as usize + 1;
            let width = last_col as usize + 1;
            let count = height
                .checked_mul(width)
                .ok_or_else(|| invalid("workbook grid size overflow"))?;
            total = total
                .checked_add(count)
                .ok_or_else(|| invalid("workbook cell count overflow"))?;
            if height > limits.max_rows || width > limits.max_columns || total > limits.max_cells {
                return Err(invalid("workbook dimensions exceed their limits"));
            }
            rows = vec![vec![CellValue::Empty; width]; height];
            for (row, col, cell) in range.cells() {
                let (start_row, start_col) = range.start().unwrap_or((0, 0));
                let text_len = match cell {
                    DataRef::String(value)
                    | DataRef::DateTimeIso(value)
                    | DataRef::DurationIso(value) => value.len(),
                    DataRef::SharedString(value) => value.len(),
                    _ => 0,
                };
                total_text = total_text
                    .checked_add(text_len)
                    .ok_or_else(|| invalid("retained workbook text length overflow"))?;
                if text_len > limits.max_text_bytes || total_text > limits.zip.max_total_bytes {
                    return Err(invalid("retained workbook text exceeds its byte limit"));
                }
                let value = match cell {
                    DataRef::Empty => CellValue::Empty,
                    DataRef::Int(value) => CellValue::Number(*value as f64),
                    DataRef::Float(value) => CellValue::Number(*value),
                    DataRef::String(value) => decode_text(value.clone(), limits)?,
                    DataRef::SharedString(value) => decode_text((*value).to_owned(), limits)?,
                    DataRef::Bool(value) => CellValue::Bool(*value),
                    DataRef::Error(value) => CellValue::Error(value.to_string()),
                    DataRef::DateTime(value) => CellValue::DateTime(value.to_string()),
                    DataRef::DateTimeIso(value) | DataRef::DurationIso(value) => {
                        CellValue::DateTime(value.clone())
                    }
                };
                rows[start_row as usize + row][start_col as usize + col] = value;
            }
        }
        sheets.push(Sheet { name, rows });
    }
    Ok(WorkbookData { sheets })
}

/// Validate workbook dimensions, sheet names, and text before allocating the output file.
pub(crate) fn validate_data(data: &WorkbookData, limits: &WorkbookLimits) -> Result<()> {
    limits.validate()?;
    if data.sheets.is_empty() || data.sheets.len() > limits.max_sheets {
        return Err(invalid(
            "workbook requires a nonempty sheet list within its limit",
        ));
    }
    let mut names = BTreeSet::new();
    let mut count = 0usize;
    let mut text_bytes = 0usize;
    for sheet in &data.sheets {
        if !names.insert(sheet.name.to_lowercase()) {
            return Err(invalid("workbook sheet names must be unique ignoring case"));
        }
        let width = sheet.rows.iter().map(Vec::len).max().unwrap_or(0);
        count = count
            .checked_add(
                sheet
                    .rows
                    .len()
                    .checked_mul(width)
                    .ok_or_else(|| invalid("workbook grid size overflow"))?,
            )
            .ok_or_else(|| invalid("workbook cell count overflow"))?;
        if sheet.rows.len() > limits.max_rows
            || width > limits.max_columns
            || count > limits.max_cells
        {
            return Err(invalid("workbook dimensions exceed their limits"));
        }
        for row in &sheet.rows {
            for cell in row {
                if let CellValue::Text(text) | CellValue::Error(text) | CellValue::DateTime(text) =
                    cell
                {
                    text_bytes = text_bytes
                        .checked_add(text.len())
                        .ok_or_else(|| invalid("workbook text length overflow"))?;
                    if text.len() > limits.max_text_bytes || text_bytes > limits.zip.max_total_bytes
                    {
                        return Err(invalid("workbook text exceeds its byte limit"));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Write a fresh XLSX workbook from typed cells within `limits`.
/// Nonfinite numbers, errors, dates, and marker-prefixed text use escaped text markers.
/// This cell-table export preserves values. It does not preserve Excel formatting or formulas.
pub fn write_xlsx(
    path: impl AsRef<Path>,
    data: &WorkbookData,
    limits: &WorkbookLimits,
) -> Result<()> {
    validate_data(data, limits)?;
    let mut workbook = rust_xlsxwriter::Workbook::new();
    for sheet in &data.sheets {
        let worksheet = workbook.add_worksheet();
        worksheet
            .set_name(&sheet.name)
            .map_err(|e| io_error("set XLSX sheet name", e))?;
        for (row_index, row) in sheet.rows.iter().enumerate() {
            for (col_index, cell) in row.iter().enumerate() {
                let r = row_index as u32;
                let c = col_index as u16;
                let special = match cell {
                    CellValue::Empty => continue,
                    CellValue::Number(number) if number.is_finite() => {
                        worksheet
                            .write_number(r, c, *number)
                            .map_err(|e| io_error("write XLSX number", e))?;
                        continue;
                    }
                    CellValue::Number(number) => format!(
                        "{MARKER}{}",
                        if number.is_nan() {
                            "nan"
                        } else if *number > 0.0 {
                            "+inf"
                        } else {
                            "-inf"
                        }
                    ),
                    CellValue::Bool(value) => {
                        worksheet
                            .write_boolean(r, c, *value)
                            .map_err(|e| io_error("write XLSX Boolean", e))?;
                        continue;
                    }
                    CellValue::Text(text) if text.starts_with(MARKER) => {
                        format!("{MARKER}text:{text}")
                    }
                    CellValue::Text(text) => text.clone(),
                    CellValue::Error(text) => format!("{MARKER}error:{text}"),
                    CellValue::DateTime(text) => format!("{MARKER}datetime:{text}"),
                };
                if special.len() > limits.max_text_bytes {
                    return Err(invalid("encoded workbook text exceeds its byte limit"));
                }
                worksheet
                    .write_string(r, c, special)
                    .map_err(|e| io_error("write XLSX text", e))?;
            }
        }
    }
    let bytes = workbook
        .save_to_buffer()
        .map_err(|e| io_error("encode XLSX workbook", e))?;
    preflight(&bytes, limits)?;
    std::fs::write(path, bytes).map_err(|e| io_error("write XLSX workbook", e))
}
