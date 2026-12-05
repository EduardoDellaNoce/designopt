//! Bounded XLSX and OpenDocument (`.ods`) cell tables with typed cells.
//!
//! Every reader selects the format from the file suffix. A path whose suffix is `.ods` in any letter case is an
//! OpenDocument spreadsheet; every other path is an Office Open XML workbook (`.xlsx`, `.xlsm`, `.xltx`, `.xltm`).
//! `.ots` templates and `.fods` flat files are not read. The writer writes XLSX only.
//!
//! The readers keep values only: numbers, text, Booleans, errors, and dates ([`CellValue`]). They never evaluate
//! a formula or run a macro or an external link; a formula cell gives the result that the program saved.
//! Formatting, merged cells, and charts are not kept. A cell fill color is data in some workbook schemas, so
//! [`read_cell_fills`] reads the fills separately, and [`read_workbook_with_cell_fills`] reads values and fills
//! from one read of the file. Rows and columns use zero-based positions from cell A1. Trailing blank rows and
//! columns are omitted on reading.
//!
//! # Reserved text markers
//!
//! XLSX cannot store NaN or infinity as a number. The writer therefore writes a nonfinite number, an error, or a
//! date as text that starts with `__designopt_io_v1__:`, and it escapes literal text with that prefix with a
//! `text:` tag. The readers decode these markers when [`WorkbookLimits::decode_markers`] is set. NaN payloads and
//! signed zero are not guaranteed to survive XLSX export; use a [run archive](crate::archive) for bit-exact
//! storage. A date from an external file is the text that the parser (calamine) supplies, and an Excel date can
//! be a serial number. No date system is converted.
//!
//! # Preflight
//!
//! The parser builds a dense cell grid, and a small compressed file can declare a very large one: a far cell
//! reference or a repeat attribute costs a few bytes. An ODS space element (`text:s`) can also declare a very
//! long text. Each value reader therefore checks the whole file before the parser runs. This check is the
//! *preflight*. The file is read once into memory, within `zip.max_file_bytes`.
//! The preflight and the parser use the same bytes, so a file that changes during the read cannot pass with one
//! content and parse with another. The preflight is the security bound: a reader that decodes only some sheets
//! still checks every sheet.
//!
//! XLSX: the ZIP rules of [`ZipLimits`] apply, and every entry expands to exactly its declared length, within
//! `zip.max_entry_bytes` and `zip.max_total_bytes`. The worksheet entries count against `max_sheets`. A
//! streaming scan of every XML part checks the cell references, the `dimension` elements, and the row indices
//! against `max_rows`, `max_columns`, and `max_cells`. It also counts the cell elements and the shared strings
//! against `max_cells`, and it rejects a document type declaration.
//!
//! OpenDocument: the package is a ZIP archive. Its member `mimetype` names the media type,
//! `META-INF/manifest.xml` lists the members and any encryption, `content.xml` holds the sheets and the automatic
//! styles, and the optional `styles.xml` holds the common styles. Step 1 below checks the archive and its
//! members first; it parses the manifest, so the XML rules of step 2 apply to the manifest in this step. Then a
//! streaming scan of each part applies steps 2 to 6 together, piece by piece in document order, so the first
//! violation in the part is reported, whether it is an XML error or a sheet, position, extent, or text error.
//! The checks:
//!
//! 1. Archive. The ZIP rules of [`ZipLimits`] apply, and every entry expands within `zip.max_entry_bytes` and
//!    `zip.max_total_bytes`. Bytes that are not a readable ZIP archive give
//!    `the .ods workbook is not a readable ZIP archive`; a limit keeps its own message. `mimetype` must hold
//!    exactly `application/vnd.oasis.opendocument.spreadsheet`, so a template fails. The manifest and
//!    `content.xml` must exist, and the manifest must hold no `manifest:encryption-data` element (a
//!    password-protected package).
//! 2. XML. Each part that the reader parses must be UTF-8 text, optionally after a byte order mark, without a
//!    document type declaration (`declares a document type`), and well-formed XML 1.0
//!    (`is not well-formed XML`): one root element with only white space, comments, and processing instructions
//!    outside it; the XML declaration only at the start; matching end tags; quoted attribute values without `<`;
//!    no repeated attribute in one tag; only the five predefined entities and character references; no `]]>` in
//!    character data; no `--` in a comment; and only XML 1.0 characters. Names use the character classes of
//!    XML 1.0 (fourth edition) Appendix B. Namespace prefixes are not resolved, so `a:b:c` is one name. The
//!    declared encoding is `UTF-8` in any letter case. A part of ASCII bytes only may also declare an
//!    ASCII-compatible encoding, because such a part reads as the same text in each of them: ASCII, Latin-1, the
//!    ISO-8859, Windows, DOS, Mac, and KOI8 code pages, the seven-bit ISO-2022-JP encodings, and their common
//!    aliases, such as `US-ASCII`, `ISO-8859-1`, `latin1`, or `windows-1252`. The name is compared in lowercase,
//!    with each run of characters other than ASCII letters, digits, and `.` read as one `_` and dropped at the
//!    ends. Other names, such as `latin01`, are errors.
//! 3. Sheets. Each `table:table` element of `content.xml` is one sheet, in document order, named by
//!    `table:name`. A sheet without a name or with an empty name, two sheets with one name, a table inside a
//!    table, more than `max_sheets` sheets, and a file without a sheet are errors.
//! 4. Positions. Every `table:table-row` element, also inside row groups and header rows, advances the row by
//!    `table:number-rows-repeated` (default 1). Every `table:table-cell` and `table:covered-table-cell` element
//!    advances the column by `table:number-columns-repeated` (default 1). A repeat count is 1 to 4,300 ASCII
//!    digits with a value of at least 1, so `+2`, ` 2`, and `0` are invalid. A very large count saturates, and
//!    step 5 then rejects an occupied cell at the saturated position.
//! 5. Extent and grid. A cell is *occupied* when it has `office:value-type`, `office:value`,
//!    `office:string-value`, `office:date-value`, `office:time-value`, `office:boolean-value`, or
//!    `table:formula`; other cells, also styled ones, are blank. The *extent* of a sheet is the rectangle from A1
//!    to the last row and the last column that hold an occupied position, repeats included; it is empty without
//!    an occupied cell. An occupied position
//!    at zero-based row 1,048,576 or column 16,384 or later fails first, whatever the limits are, because the
//!    parser would drop it with only a log warning. Then the extent must meet `max_rows` and `max_columns`
//!    (`worksheet dimensions exceed workbook limits`), and the sum of the extents must meet `max_cells`
//!    (`workbook sheets exceed max_cells together`).
//! 6. Text. The text of an occupied cell is the unescaped `office:string-value` when present. For
//!    `office:value-type="string"` without it, the text is the decoded character data outside `office:annotation`
//!    elements, plus `text:c` (default 1) spaces for each `text:s`, plus one line feed for each `text:p` after
//!    the first. Each cell text must meet `max_text_bytes` UTF-8 bytes (`workbook text exceeds its byte limit`).
//!    The total over all sheets, counted once per repeated position, must meet `zip.max_total_bytes`
//!    (`workbook text exceeds zip.max_total_bytes`). The total also counts each `table:formula` once per
//!    position, because the parser keeps a copy for every position.
//!
//! The scan compares qualified names, such as `table:table-row`, because the parser compares them too. A
//! namespace-resolving scan would let a prefix bound to another URI hide a sheet that the parser still builds.
//! The occupied cells include every cell that the parser stores, so the bounds of the scan hold for the parser
//! result, and no reader returns a silently truncated sheet. The checks need no document tree, so the scan
//! streams each part.
//!
//! After the preflight, the parser reads the same bytes. Its sheet names must equal the preflight names
//! (`the .ods workbook cannot be parsed: its sheets differ from the preflight`), and a parser failure gives
//! `Io("parse ODS workbook: ...")`. A float, percentage, or currency cell gives `Number`, a Boolean `Bool`, a
//! date or time `DateTime` (the ISO text), and nonempty text `Text` (with the marker rule). A blank cell, an
//! empty text, and a formula without a saved result give `Empty`. OpenDocument has no error value type, so a
//! program that saves an error result writes it with the extension attribute `calcext:value-type="error"`.
//! An occupied cell with this attribute gives `Error` at each repeated position, with the parser value as text:
//! - text as it is, also empty text;
//! - a number in the shortest decimal digits that read back as the same `f64`: zero and magnitudes from `1e-4`
//!   to below `1e16` in fixed point with at least one decimal, such as `1.0`, and other magnitudes with an
//!   exponent that has a sign and at least two digits, such as `1e+16`; NaN and the infinities as `nan`, `inf`,
//!   and `-inf`;
//! - a Boolean as `True` or `False`;
//! - a date or time as `YYYY-MM-DD HH:MM:SS`, such as `2024-01-02 03:04:05` for `2024-01-02T03:04:05`, or as
//!   `HH:MM:SS`, such as `03:04:05` for `PT03H04M05S`, with `.ffffff` microseconds when they are not zero. A
//!   date or time text that does not parse stays as it is.
//!
//! An error position that the parser leaves out, in a row that it returns, gives `Error("")`, so an error cell
//! never reads as blank.

use crate::bounded_zip::{ZipLimits, checked_zip, read_bounded};
use crate::opendocument;
use crate::{Result, invalid, io_error};
use calamine::{DataRef, Reader, ReaderRef, Xlsx};
use quick_xml::events::Event;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read, Seek};
use std::path::Path;

const MARKER: &str = "__designopt_io_v1__:";

/// A typed workbook cell value. `Empty` is distinct from zero, `false`, NaN, and (in XLSX) empty text.
#[derive(Clone, Debug, PartialEq)]
pub enum CellValue {
    /// A blank cell. An OpenDocument cell with empty text also reads as `Empty`.
    Empty,
    /// A double-precision value, including NaN and signed infinity.
    Number(f64),
    /// Literal UTF-8 text. The writer never writes text as a formula.
    Text(String),
    /// A Boolean value.
    Bool(bool),
    /// An error result as text, such as `#DIV/0!`.
    Error(String),
    /// A date or time as the text that the parser supplies. The writer stores it as a reserved text marker.
    DateTime(String),
}

/// A named sheet. Each inner vector is one row, starting at column 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// The sheet name. The writer requires names that are unique ignoring letter case and valid in Excel.
    pub name: String,
    /// A possibly ragged cell grid. Missing tail cells are blank.
    pub rows: Vec<Vec<CellValue>>,
}

/// The sheets of one workbook.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkbookData {
    /// Sheets in workbook (XLSX) or document (ODS) order.
    pub sheets: Vec<Sheet>,
}

/// The fill color of each cell of one sheet, as red, green, and blue bytes.
/// The key is the zero-based `(row, column)` position. A cell without a resolved fill has no entry.
pub type CellFills = BTreeMap<(usize, usize), [u8; 3]>;

/// Resource bounds for reading and writing workbooks. All counts must be positive.
#[derive(Clone, Debug)]
pub struct WorkbookLimits {
    /// ZIP container limits. `zip.max_total_bytes` also bounds the sum of all retained text.
    /// Default: [`ZipLimits::default`].
    pub zip: ZipLimits,
    /// Maximum number of sheets. Default: 64.
    pub max_sheets: usize,
    /// Maximum row count per sheet, measured from row 0. At most 1,048,576, the Excel grid. Default: 100000.
    pub max_rows: usize,
    /// Maximum column count per sheet, measured from column 0. At most 16,384, the Excel grid. Default: 4096.
    pub max_columns: usize,
    /// Maximum sum of the dense sheet rectangles from A1, blank cells included. Default: 2000000.
    pub max_cells: usize,
    /// Maximum UTF-8 byte length of one text cell. Default: 128 KiB.
    pub max_text_bytes: usize,
    /// Decode the [reserved text markers](self#reserved-text-markers) of this crate. Set it to `false` to read
    /// external text that may start with the marker prefix literally. Default: `true`.
    pub decode_markers: bool,
}

impl Default for WorkbookLimits {
    /// Return the default of each field.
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
    /// Check that the limits are usable.
    ///
    /// # Errors
    ///
    /// The errors of [`ZipLimits::validate`], and `InvalidInput` when a count is 0, or `max_rows` or
    /// `max_columns` exceeds the Excel grid.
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
pub(crate) fn decode_text(text: String, limits: &WorkbookLimits) -> Result<CellValue> {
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
        _ => return Err(invalid("unknown DesignOptRs workbook cell marker")),
    })
}

/// Return whether `path` names an OpenDocument spreadsheet: its suffix is `.ods` in any ASCII letter case.
fn is_opendocument(path: &Path) -> bool {
    path.extension()
        .and_then(|suffix| suffix.to_str())
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case("ods"))
}

/// Read every sheet of an XLSX or ODS file into typed cells, in workbook or document order.
///
/// The [module documentation](self) states the format rule and the cell values. Each sheet is a dense grid from
/// cell A1, so leading blank rows and columns keep their positions.
///
/// # Errors
///
/// Invalid `limits` (see [`WorkbookLimits::validate`]); `Io` when the file cannot be read or the parser
/// rejects it; every [preflight](self#preflight) error; and `InvalidInput` when the decoded sheets exceed the
/// sheet, dimension, cell, or text limits, or a reserved marker has an unknown tag.
pub fn read_workbook(path: impl AsRef<Path>, limits: &WorkbookLimits) -> Result<WorkbookData> {
    read_workbook_without_sheets(path, limits, &[])
}

/// Read a workbook like [`read_workbook`], but leave the sheets named in `skip` undecoded.
///
/// Names match exactly. A skipped sheet is absent from the result, and its cells do not count against the
/// dimension, cell, and text limits of the decoded sheets. The [preflight](self#preflight) and the `max_sheets`
/// check still cover every sheet. The ODS parser builds every sheet
/// when it opens the file, so a skipped `.ods` sheet still costs its parse.
///
/// # Errors
///
/// The errors of [`read_workbook`].
pub fn read_workbook_without_sheets(
    path: impl AsRef<Path>,
    limits: &WorkbookLimits,
    skip: &[&str],
) -> Result<WorkbookData> {
    let path = path.as_ref();
    if is_opendocument(path) {
        let (bytes, scan) = opendocument::read_checked(path, limits, None)?;
        let sheets =
            opendocument::decode_sheets(&bytes, &scan, limits, |_, name| !skip.contains(&name))?;
        return Ok(WorkbookData { sheets });
    }
    let bytes = read_checked_bytes(path, limits)?;
    decode_workbook(&bytes, limits, skip)
}

/// Read the values like [`read_workbook_without_sheets`] and the fills of `fill_sheet` like
/// [`read_cell_fills`], from one read of the file.
///
/// `fill_sheet` can be a skipped sheet. A schema whose fills are data uses this function to open, read, and
/// check the file once instead of twice.
///
/// # Errors
///
/// The errors of [`read_workbook_without_sheets`], then those of [`read_cell_fills`]. Exception for `.ods`:
/// the preflight also parses `styles.xml` when `fill_sheet` exists, so a malformed `styles.xml` fails before
/// the values are decoded.
pub fn read_workbook_with_cell_fills(
    path: impl AsRef<Path>,
    limits: &WorkbookLimits,
    skip: &[&str],
    fill_sheet: &str,
) -> Result<(WorkbookData, CellFills)> {
    let path = path.as_ref();
    if is_opendocument(path) {
        let (bytes, scan) = opendocument::read_checked(path, limits, Some(fill_sheet))?;
        let sheets =
            opendocument::decode_sheets(&bytes, &scan, limits, |_, name| !skip.contains(&name))?;
        return Ok((WorkbookData { sheets }, scan.into_fills(fill_sheet)?));
    }
    let bytes = read_checked_bytes(path, limits)?;
    let data = decode_workbook(&bytes, limits, skip)?;
    let fills = cell_fills_of(&bytes, fill_sheet, limits)?;
    Ok((data, fills))
}

/// Decode every sheet of checked XLSX bytes except the sheets named in `skip`, in workbook order.
/// Input: bytes that passed `read_checked_bytes`. Output: the values of `read_workbook_without_sheets`.
fn decode_workbook(bytes: &[u8], limits: &WorkbookLimits, skip: &[&str]) -> Result<WorkbookData> {
    let (mut workbook, names) = parse_checked_workbook(bytes, limits)?;
    let mut sheets = Vec::with_capacity(names.len());
    let mut totals = DecodedTotals::default();
    for name in names {
        if skip.contains(&name.as_str()) {
            continue;
        }
        sheets.push(decode_sheet(&mut workbook, name, limits, &mut totals)?);
    }
    Ok(WorkbookData { sheets })
}

/// Choice of the one sheet that `read_workbook_sheet` decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SheetSelection<'a> {
    /// The first sheet in workbook order (XLSX) or document order (ODS).
    First,
    /// The sheet whose name matches exactly.
    Named(&'a str),
}

/// Read one sheet of a workbook, chosen by position or exact name, and leave the others undecoded.
///
/// Output: the selected sheet with the cells of [`read_workbook`], or `None` when the workbook has no such sheet.
/// The [preflight](self#preflight) and the `max_sheets` check still cover every sheet. Only the selected sheet
/// counts against the dimension, cell, and text limits of the decoded sheets, so another sheet that would fail
/// only in the decode stage does not block this read. The ODS parser
/// still builds every sheet when it opens the file.
///
/// # Errors
///
/// The errors of [`read_workbook`], for the selected sheet only in the decode stage.
pub fn read_workbook_sheet(
    path: impl AsRef<Path>,
    limits: &WorkbookLimits,
    selection: SheetSelection<'_>,
) -> Result<Option<Sheet>> {
    let path = path.as_ref();
    if is_opendocument(path) {
        let (bytes, scan) = opendocument::read_checked(path, limits, None)?;
        let wanted = match selection {
            SheetSelection::First => (!scan.sheets.is_empty()).then_some(0),
            SheetSelection::Named(name) => scan.sheets.iter().position(|sheet| sheet.name == name),
        };
        let mut sheets =
            opendocument::decode_sheets(&bytes, &scan, limits, |index, _| Some(index) == wanted)?;
        return Ok(sheets.pop());
    }
    let bytes = read_checked_bytes(path, limits)?;
    let (mut workbook, names) = parse_checked_workbook(&bytes, limits)?;
    let selected = match selection {
        SheetSelection::First => names.into_iter().next(),
        SheetSelection::Named(wanted) => names.into_iter().find(|name| name == wanted),
    };
    selected
        .map(|name| decode_sheet(&mut workbook, name, limits, &mut DecodedTotals::default()))
        .transpose()
}

/// An XLSX parser over the bounded in-memory file bytes.
type WorkbookParser<'a> = Xlsx<Cursor<&'a [u8]>>;

/// Validate the limits, read the bounded file, and run the file-level preflight.
/// Return the file bytes for `parse_checked_workbook` and `cell_fills_of`.
fn read_checked_bytes(path: impl AsRef<Path>, limits: &WorkbookLimits) -> Result<Vec<u8>> {
    limits.validate()?;
    let file = std::fs::File::open(path).map_err(|e| io_error("open XLSX workbook", e))?;
    let bytes = read_bounded(file, limits.zip.max_file_bytes)?;
    preflight(&bytes, limits)?;
    Ok(bytes)
}

/// Parse workbook bytes that passed `read_checked_bytes`.
/// Return the parser and the sheet names in workbook order. A sheet count above the limit is an error.
fn parse_checked_workbook<'a>(
    bytes: &'a [u8],
    limits: &WorkbookLimits,
) -> Result<(WorkbookParser<'a>, Vec<String>)> {
    let workbook = Xlsx::new(Cursor::new(bytes)).map_err(|e| io_error("parse XLSX workbook", e))?;
    let names = workbook.sheet_names().to_vec();
    if names.len() > limits.max_sheets {
        return Err(invalid("workbook sheet count exceeds its limit"));
    }
    Ok((workbook, names))
}

/// Running dense-cell and retained-text totals over the sheets that one read decodes.
#[derive(Default)]
pub(crate) struct DecodedTotals {
    /// Sum of the dense rectangles of the decoded sheets, including blank cells.
    cells: usize,
    /// Sum of the UTF-8 lengths of the retained text cells.
    text_bytes: usize,
}

/// Add the dense `height` by `width` grid of one decoded sheet to `totals`, and check the decode limits.
///
/// Errors: `workbook grid size overflow` or `workbook cell count overflow` for arithmetic overflow, and
/// `workbook dimensions exceed their limits` for `max_rows`, `max_columns`, or the running `max_cells` total.
pub(crate) fn add_decoded_grid(
    totals: &mut DecodedTotals,
    height: usize,
    width: usize,
    limits: &WorkbookLimits,
) -> Result<()> {
    let count = height
        .checked_mul(width)
        .ok_or_else(|| invalid("workbook grid size overflow"))?;
    totals.cells = totals
        .cells
        .checked_add(count)
        .ok_or_else(|| invalid("workbook cell count overflow"))?;
    if height > limits.max_rows || width > limits.max_columns || totals.cells > limits.max_cells {
        return Err(invalid("workbook dimensions exceed their limits"));
    }
    Ok(())
}

/// Add the UTF-8 length of one retained text cell to `totals`, and check the per-cell and total text limits.
///
/// Errors: `retained workbook text length overflow`, or `retained workbook text exceeds its byte limit` when
/// the cell exceeds `max_text_bytes` or the running total exceeds `zip.max_total_bytes`.
pub(crate) fn add_decoded_text(
    totals: &mut DecodedTotals,
    text_len: usize,
    limits: &WorkbookLimits,
) -> Result<()> {
    totals.text_bytes = totals
        .text_bytes
        .checked_add(text_len)
        .ok_or_else(|| invalid("retained workbook text length overflow"))?;
    if text_len > limits.max_text_bytes || totals.text_bytes > limits.zip.max_total_bytes {
        return Err(invalid("retained workbook text exceeds its byte limit"));
    }
    Ok(())
}

/// Decode one named sheet into a dense typed grid that preserves leading blank positions.
/// Add its bounding rectangle and its text to `totals`, and reject the sheet when a limit is exceeded.
fn decode_sheet(
    workbook: &mut WorkbookParser,
    name: String,
    limits: &WorkbookLimits,
    totals: &mut DecodedTotals,
) -> Result<Sheet> {
    let range = workbook
        .worksheet_range_ref(&name)
        .map_err(|e| io_error("read XLSX sheet", e))?;
    let mut rows = Vec::new();
    if let Some((last_row, last_col)) = range.end() {
        let height = last_row as usize + 1;
        let width = last_col as usize + 1;
        add_decoded_grid(totals, height, width, limits)?;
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
            add_decoded_text(totals, text_len, limits)?;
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
    Ok(Sheet { name, rows })
}

/// The legacy Excel palette that an `indexed` fill color addresses, as red, green, and blue bytes.
const INDEXED_COLORS: [[u8; 3]; 64] = [
    [0x00, 0x00, 0x00],
    [0xFF, 0xFF, 0xFF],
    [0xFF, 0x00, 0x00],
    [0x00, 0xFF, 0x00],
    [0x00, 0x00, 0xFF],
    [0xFF, 0xFF, 0x00],
    [0xFF, 0x00, 0xFF],
    [0x00, 0xFF, 0xFF],
    [0x00, 0x00, 0x00],
    [0xFF, 0xFF, 0xFF],
    [0xFF, 0x00, 0x00],
    [0x00, 0xFF, 0x00],
    [0x00, 0x00, 0xFF],
    [0xFF, 0xFF, 0x00],
    [0xFF, 0x00, 0xFF],
    [0x00, 0xFF, 0xFF],
    [0x80, 0x00, 0x00],
    [0x00, 0x80, 0x00],
    [0x00, 0x00, 0x80],
    [0x80, 0x80, 0x00],
    [0x80, 0x00, 0x80],
    [0x00, 0x80, 0x80],
    [0xC0, 0xC0, 0xC0],
    [0x80, 0x80, 0x80],
    [0x99, 0x99, 0xFF],
    [0x99, 0x33, 0x66],
    [0xFF, 0xFF, 0xCC],
    [0xCC, 0xFF, 0xFF],
    [0x66, 0x00, 0x66],
    [0xFF, 0x80, 0x80],
    [0x00, 0x66, 0xCC],
    [0xCC, 0xCC, 0xFF],
    [0x00, 0x00, 0x80],
    [0xFF, 0x00, 0xFF],
    [0xFF, 0xFF, 0x00],
    [0x00, 0xFF, 0xFF],
    [0x80, 0x00, 0x80],
    [0x80, 0x00, 0x00],
    [0x00, 0x80, 0x80],
    [0x00, 0x00, 0xFF],
    [0x00, 0xCC, 0xFF],
    [0xCC, 0xFF, 0xFF],
    [0xCC, 0xFF, 0xCC],
    [0xFF, 0xFF, 0x99],
    [0x99, 0xCC, 0xFF],
    [0xFF, 0x99, 0xCC],
    [0xCC, 0x99, 0xFF],
    [0xFF, 0xCC, 0x99],
    [0x33, 0x66, 0xFF],
    [0x33, 0xCC, 0xCC],
    [0x99, 0xCC, 0x00],
    [0xFF, 0xCC, 0x00],
    [0xFF, 0x99, 0x00],
    [0xFF, 0x66, 0x00],
    [0x66, 0x66, 0x99],
    [0x96, 0x96, 0x96],
    [0x00, 0x33, 0x66],
    [0x33, 0x99, 0x66],
    [0x00, 0x33, 0x00],
    [0x33, 0x33, 0x00],
    [0x99, 0x33, 0x00],
    [0x99, 0x33, 0x66],
    [0x33, 0x33, 0x99],
    [0x33, 0x33, 0x33],
];

/// Read the fill color of each cell of one named sheet of an XLSX or ODS file.
///
/// Output: a [`CellFills`] map. A cell without a resolved fill has no entry. Conditional formats, row and column
/// default styles, and gradient fills are not resolved.
///
/// XLSX: a cell names a row of the `cellXfs` style table, and this row names a `fills` entry. The foreground
/// color of a pattern fill is an `rgb` value, an `indexed` palette entry, or a `theme` entry with its `tint`.
/// Excel numbers the first four theme colors in swapped pairs: the theme lists dark 1, light 1, dark 2, and
/// light 2, and a cell counts light 1, dark 1, light 2, and dark 2. A missing style part gives an empty map.
///
/// ODS: after the [preflight](self#preflight), the reader collects the table-cell styles (`style:style` with
/// `style:family="table-cell"`): first those of `office:automatic-styles` in `content.xml`, then those of
/// `office:styles` and `office:automatic-styles` in the optional `styles.xml`. The first definition of a name
/// wins. A cell with `table:style-name` follows the `style:parent-style-name` chain until a style holds
/// `fo:background-color` on its `style:table-cell-properties` child. `#` and six hexadecimal digits in any
/// letter case is the fill; `transparent` or another value is no fill. A missing name, a cycle, or a chain of
/// more than 16 styles gives no fill. A position gets a fill only inside the extent of its sheet.
///
/// # Errors
///
/// Invalid `limits`; `Io` when the file cannot be read; the ZIP rules of [`ZipLimits`] (XLSX) or every
/// preflight error (ODS); `InvalidInput("missing worksheet: <sheet>")` when the workbook has no such sheet; and
/// `InvalidInput` for malformed XML in a part that the reader parses, or (XLSX) a styled cell beyond `max_rows`
/// or `max_columns`.
pub fn read_cell_fills(
    path: impl AsRef<Path>,
    sheet: &str,
    limits: &WorkbookLimits,
) -> Result<CellFills> {
    let path = path.as_ref();
    if is_opendocument(path) {
        let (_, scan) = opendocument::read_checked(path, limits, Some(sheet))?;
        return scan.into_fills(sheet);
    }
    limits.validate()?;
    let file = std::fs::File::open(path).map_err(|e| io_error("open XLSX workbook", e))?;
    let bytes = read_bounded(file, limits.zip.max_file_bytes)?;
    cell_fills_of(&bytes, sheet, limits)
}

/// Read the fill colors of one named worksheet from bounded file bytes, as `read_cell_fills` does.
fn cell_fills_of(bytes: &[u8], sheet: &str, limits: &WorkbookLimits) -> Result<CellFills> {
    let mut zip = checked_zip(bytes, &limits.zip)?;
    let part = worksheet_part(&mut zip, sheet, limits)?;
    let mut fills = BTreeMap::new();
    let Some(styles) = zip_part(&mut zip, "xl/styles.xml", limits)? else {
        return Ok(fills);
    };
    let theme = match zip_part(&mut zip, "xl/theme/theme1.xml", limits)? {
        Some(bytes) => theme_colors(&bytes)?,
        None => Vec::new(),
    };
    let styles = style_fill_colors(&styles, &theme)?;
    let worksheet = zip_part(&mut zip, &part, limits)?
        .ok_or_else(|| invalid(format!("workbook has no part {part}")))?;
    let mut reader = quick_xml::Reader::from_reader(worksheet.as_slice());
    loop {
        match xml_event(&mut reader)? {
            Event::Start(tag) | Event::Empty(tag) if tag.local_name().as_ref() == b"c" => {
                let (Some(reference), Some(style)) = (
                    xml_attribute(&tag, b"r")?,
                    xml_attribute(&tag, b"s")?.and_then(|text| text.parse::<usize>().ok()),
                ) else {
                    continue;
                };
                let (row, column) = cell_bound(reference.as_bytes())?;
                if row > limits.max_rows || column > limits.max_columns {
                    return Err(invalid("workbook dimensions exceed their limits"));
                }
                if let Some(color) = styles.get(style).copied().flatten() {
                    fills.insert((row - 1, column - 1), color);
                }
            }
            Event::Eof => return Ok(fills),
            _ => {}
        }
    }
}

/// Return one expanded ZIP part, or `None` when the workbook does not have it.
fn zip_part<R: Read + Seek>(
    zip: &mut zip::ZipArchive<R>,
    name: &str,
    limits: &WorkbookLimits,
) -> Result<Option<Vec<u8>>> {
    match zip.by_name(name) {
        Ok(entry) => read_bounded(entry, limits.zip.max_entry_bytes).map(Some),
        Err(zip::result::ZipError::FileNotFound) => Ok(None),
        Err(error) => Err(io_error("read XLSX ZIP entry", error)),
    }
}

/// Read the next XML event from a byte slice, or return a parse error.
fn xml_event<'a>(reader: &mut quick_xml::Reader<&'a [u8]>) -> Result<Event<'a>> {
    reader
        .read_event()
        .map_err(|e| invalid(format!("invalid workbook XML: {e}")))
}

/// Return one decoded attribute of an XML tag, matched on its name without a namespace.
fn xml_attribute(tag: &quick_xml::events::BytesStart<'_>, name: &[u8]) -> Result<Option<String>> {
    for attribute in tag.attributes() {
        let attribute = attribute.map_err(|e| invalid(format!("invalid XML attribute: {e}")))?;
        if attribute.key.local_name().as_ref() == name {
            let value = attribute
                .unescape_value()
                .map_err(|e| invalid(format!("invalid XML attribute value: {e}")))?;
            return Ok(Some(value.into_owned()));
        }
    }
    Ok(None)
}

/// Return the ZIP part name of a named sheet through the workbook list and its relationships.
fn worksheet_part<R: Read + Seek>(
    zip: &mut zip::ZipArchive<R>,
    sheet: &str,
    limits: &WorkbookLimits,
) -> Result<String> {
    let missing = || invalid(format!("missing worksheet: {sheet}"));
    let workbook = zip_part(zip, "xl/workbook.xml", limits)?.ok_or_else(missing)?;
    let relationships = zip_part(zip, "xl/_rels/workbook.xml.rels", limits)?.ok_or_else(missing)?;
    let mut reader = quick_xml::Reader::from_reader(workbook.as_slice());
    let identifier = loop {
        match xml_event(&mut reader)? {
            Event::Start(tag) | Event::Empty(tag)
                if tag.local_name().as_ref() == b"sheet"
                    && xml_attribute(&tag, b"name")?.as_deref() == Some(sheet) =>
            {
                break xml_attribute(&tag, b"id")?.ok_or_else(missing)?;
            }
            Event::Eof => return Err(missing()),
            _ => {}
        }
    };
    let mut reader = quick_xml::Reader::from_reader(relationships.as_slice());
    loop {
        match xml_event(&mut reader)? {
            Event::Start(tag) | Event::Empty(tag)
                if tag.local_name().as_ref() == b"Relationship"
                    && xml_attribute(&tag, b"Id")?.as_deref() == Some(identifier.as_str()) =>
            {
                let target = xml_attribute(&tag, b"Target")?.ok_or_else(missing)?;
                // A target is absolute within the package, or relative to the `xl` folder.
                return Ok(match target.strip_prefix('/') {
                    Some(absolute) => absolute.to_owned(),
                    None => format!("xl/{target}"),
                });
            }
            Event::Eof => return Err(missing()),
            _ => {}
        }
    }
}

/// Return the theme scheme colors in scheme order. An entry without a valid color keeps its place as `None`,
/// because a cell addresses a theme color by its position.
fn theme_colors(theme: &[u8]) -> Result<Vec<Option<[u8; 3]>>> {
    let mut reader = quick_xml::Reader::from_reader(theme);
    let mut colors = Vec::new();
    let mut depth = None;
    loop {
        match xml_event(&mut reader)? {
            Event::Start(tag) => match depth {
                None if tag.local_name().as_ref() == b"clrScheme" => depth = Some(0),
                Some(0) => {
                    colors.push(None);
                    depth = Some(1);
                }
                Some(level) => depth = Some(level + 1),
                None => {}
            },
            Event::Empty(tag) if depth == Some(1) => {
                let value = match xml_attribute(&tag, b"lastClr")? {
                    Some(value) => Some(value),
                    None => xml_attribute(&tag, b"val")?,
                };
                if let Some(slot) = colors.last_mut() {
                    *slot = value.as_deref().and_then(hexadecimal_color);
                }
            }
            Event::End(_) => match depth {
                Some(0) => return Ok(colors),
                Some(level) => depth = Some(level - 1),
                None => {}
            },
            Event::Eof => return Ok(colors),
            _ => {}
        }
    }
}

/// Return the resolved fill color of each `cellXfs` style row.
fn style_fill_colors(styles: &[u8], theme: &[Option<[u8; 3]>]) -> Result<Vec<Option<[u8; 3]>>> {
    let mut reader = quick_xml::Reader::from_reader(styles);
    let mut fills: Vec<Option<[u8; 3]>> = Vec::new();
    let mut output = Vec::new();
    let mut in_fills = false;
    let mut in_cell_formats = false;
    let mut pattern = false;
    loop {
        match xml_event(&mut reader)? {
            Event::Start(tag) | Event::Empty(tag) => match tag.local_name().as_ref() {
                b"fills" => in_fills = true,
                b"cellXfs" => in_cell_formats = true,
                b"fill" if in_fills => {
                    fills.push(None);
                    pattern = false;
                }
                b"patternFill" if in_fills => {
                    let kind = xml_attribute(&tag, b"patternType")?;
                    pattern = kind.is_some_and(|kind| kind != "none");
                }
                b"fgColor" if in_fills && pattern => {
                    if let Some(slot) = fills.last_mut() {
                        *slot = resolved_color(&tag, theme)?;
                    }
                }
                b"xf" if in_cell_formats => {
                    let fill = xml_attribute(&tag, b"fillId")?
                        .and_then(|text| text.parse::<usize>().ok())
                        .and_then(|index| fills.get(index).copied().flatten());
                    output.push(fill);
                }
                _ => {}
            },
            Event::End(tag) => match tag.local_name().as_ref() {
                b"fills" => in_fills = false,
                b"cellXfs" => in_cell_formats = false,
                _ => {}
            },
            Event::Eof => return Ok(output),
            _ => {}
        }
    }
}

/// Resolve an `rgb`, `indexed`, or `theme` color element. An unresolved color returns `None`.
fn resolved_color(
    tag: &quick_xml::events::BytesStart<'_>,
    theme: &[Option<[u8; 3]>],
) -> Result<Option<[u8; 3]>> {
    if let Some(text) = xml_attribute(tag, b"rgb")? {
        let start = text.len().saturating_sub(6);
        return Ok(text.get(start..).and_then(hexadecimal_color));
    }
    if let Some(text) = xml_attribute(tag, b"indexed")? {
        return Ok(text
            .parse::<usize>()
            .ok()
            .and_then(|index| INDEXED_COLORS.get(index).copied()));
    }
    let Some(text) = xml_attribute(tag, b"theme")? else {
        return Ok(None);
    };
    let Ok(index) = text.parse::<usize>() else {
        return Ok(None);
    };
    let scheme_index = match index {
        0 => 1,
        1 => 0,
        2 => 3,
        3 => 2,
        other => other,
    };
    let Some(color) = theme.get(scheme_index).copied().flatten() else {
        return Ok(None);
    };
    let tint = xml_attribute(tag, b"tint")?
        .and_then(|text| text.parse::<f64>().ok())
        .filter(|tint| tint.is_finite())
        .unwrap_or(0.0);
    Ok(Some(tinted_color(color, tint)))
}

/// Parse six hexadecimal digits into red, green, and blue bytes.
fn hexadecimal_color(text: &str) -> Option<[u8; 3]> {
    if text.len() != 6 || !text.is_ascii() {
        return None;
    }
    Some([
        u8::from_str_radix(&text[0..2], 16).ok()?,
        u8::from_str_radix(&text[2..4], 16).ok()?,
        u8::from_str_radix(&text[4..6], 16).ok()?,
    ])
}

/// Apply an Excel tint in `[-1, 1]` to one color. A tint of -1 gives black, 0 no change, and 1 white.
/// A negative tint scales the luminance of the hue-luminance-saturation form toward black.
/// A positive tint blends the luminance toward white.
fn tinted_color(color: [u8; 3], tint: f64) -> [u8; 3] {
    if tint == 0.0 {
        return color;
    }
    let [red, green, blue] = color.map(|value| f64::from(value) / 255.0);
    let largest = red.max(green).max(blue);
    let smallest = red.min(green).min(blue);
    let luminance = (largest + smallest) / 2.0;
    let range = largest - smallest;
    let (hue, saturation) = if range == 0.0 {
        (0.0, 0.0)
    } else {
        let saturation = if luminance <= 0.5 {
            range / (largest + smallest)
        } else {
            range / (2.0 - largest - smallest)
        };
        let sector = if red == largest {
            (green - blue) / range
        } else if green == largest {
            2.0 + (blue - red) / range
        } else {
            4.0 + (red - green) / range
        };
        ((sector / 6.0).rem_euclid(1.0), saturation)
    };
    let luminance = if tint < 0.0 {
        luminance * (1.0 + tint)
    } else {
        luminance * (1.0 - tint) + tint
    };
    let upper = if luminance <= 0.5 {
        luminance * (1.0 + saturation)
    } else {
        luminance + saturation - luminance * saturation
    };
    let lower = 2.0 * luminance - upper;
    let channel = |hue: f64| {
        let hue = hue.rem_euclid(1.0);
        let value = if hue < 1.0 / 6.0 {
            lower + (upper - lower) * hue * 6.0
        } else if hue < 0.5 {
            upper
        } else if hue < 2.0 / 3.0 {
            lower + (upper - lower) * (2.0 / 3.0 - hue) * 6.0
        } else {
            lower
        };
        (value * 255.0).round().clamp(0.0, 255.0) as u8
    };
    [
        channel(hue + 1.0 / 3.0),
        channel(hue),
        channel(hue - 1.0 / 3.0),
    ]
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

/// Return the cell count that the reader preflight assigns to a workbook that `encode_xlsx` encodes.
///
/// The writer (rust_xlsxwriter) records each sheet dimension from A1 to its last written cell.
/// An `Empty` cell and empty text are not written. A sheet without a written cell has dimension A1,
/// so the preflight counts one cell for it. `validate_data` counts zero cells for such a sheet.
/// Return the sum of these rectangles over all sheets. The caller has validated the dimensions.
fn preflight_cell_count(data: &WorkbookData) -> usize {
    data.sheets
        .iter()
        .map(|sheet| {
            let mut extent = (1, 1);
            for (row_index, row) in sheet.rows.iter().enumerate() {
                for (col_index, cell) in row.iter().enumerate() {
                    let written = match cell {
                        CellValue::Empty => false,
                        CellValue::Text(text) => !text.is_empty(),
                        _ => true,
                    };
                    if written {
                        extent.0 = extent.0.max(row_index + 1);
                        extent.1 = extent.1.max(col_index + 1);
                    }
                }
            }
            extent.0 * extent.1
        })
        .sum()
}

/// Encode a new XLSX workbook like [`encode_xlsx`] and write it to `path`, replacing an existing file.
///
/// An encoding error returns before the destination changes. For several files that must change together, see
/// [`staged_output_files`](crate::outputs::staged_output_files).
///
/// # Errors
///
/// The errors of [`encode_xlsx`], and `Io` when the file cannot be written.
pub fn write_xlsx(
    path: impl AsRef<Path>,
    data: &WorkbookData,
    limits: &WorkbookLimits,
) -> Result<()> {
    let bytes = encode_xlsx(data, limits)?;
    std::fs::write(path, bytes).map_err(|e| io_error("write XLSX workbook", e))
}

/// Encode a new XLSX workbook from typed cells and return the file bytes.
///
/// A finite number is a numeric cell, a Boolean a Boolean cell, and text a text cell; text is never a formula
/// or an error value. `Empty` and empty text write no cell. Nonfinite numbers, errors, dates, and text that
/// starts with the marker prefix use [reserved text markers](self#reserved-text-markers). Values are kept;
/// formatting and formulas are not. The whole file is built in memory.
///
/// # Errors
///
/// - Before encoding: invalid `limits`, no sheet, more than `max_sheets` sheets, sheet names that repeat
///   ignoring letter case, or a grid or text beyond the limits, as `InvalidInput`.
/// - `Io` when the XLSX writer rejects a sheet name or a value, such as a text of more than 32,767 characters.
/// - `InvalidInput` when a marker text exceeds `max_text_bytes`, or the encoded bytes break the ZIP limits or
///   exceed the cell count that the reader preflight would assign.
pub fn encode_xlsx(data: &WorkbookData, limits: &WorkbookLimits) -> Result<Vec<u8>> {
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
    // Check the compressed size, entry names, entry count, and expanded sizes from the ZIP directory.
    checked_zip(&bytes, &limits.zip)?;
    if preflight_cell_count(data) > limits.max_cells {
        return Err(invalid("workbook sheet or cell count exceeds its limit"));
    }
    Ok(bytes)
}
