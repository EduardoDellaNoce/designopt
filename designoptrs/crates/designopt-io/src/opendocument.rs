//! Bounded OpenDocument spreadsheet (`.ods`) input for the format-neutral readers of `crate::workbook`.
//!
//! An OpenDocument spreadsheet is a ZIP archive. Its member `mimetype` names the media type,
//! `META-INF/manifest.xml` lists the members and any encryption, `content.xml` holds the sheets and the
//! automatic styles, and the optional `styles.xml` holds the common (named) styles. The parser, calamine 0.37,
//! builds every sheet when it opens the file. The reader therefore checks the whole file first. This check is the
//! preflight.
//!
//! Behavior, in check order:
//!
//! 1. One read. The caller reads the file once into memory, bounded by `zip.max_file_bytes`. The preflight and
//!    the parser use the same bytes, so a file that changes during the read cannot pass the preflight with one
//!    content and parse another.
//! 2. Archive. `checked_zip` applies the ZIP limits, and every entry is expanded within `zip.max_entry_bytes` and
//!    `zip.max_total_bytes`, as the XLSX preflight does. Bytes that are not a readable ZIP archive give
//!    `the .ods workbook is not a readable ZIP archive`; a limit keeps its own message. The member `mimetype`
//!    must hold exactly `application/vnd.oasis.opendocument.spreadsheet`, so a template fails. The members
//!    `META-INF/manifest.xml` and `content.xml` must exist, and the manifest must hold no
//!    `manifest:encryption-data` element (a password-protected package). Every parsed XML part must be UTF-8
//!    text without a document type declaration (`declares a document type`), and it must be well-formed XML 1.0
//!    (`is not well-formed XML`): one root element with only white space, comments, and processing instructions
//!    outside it, the XML declaration only at the start, matching end tags, and every piece of markup, also one
//!    that the scan does not read, within the syntax rules of `crate::xml_syntax`: characters, names, attributes,
//!    references, character data, comments, processing instructions, and the XML declaration, whose encoding
//!    is UTF-8, or, for a part of ASCII bytes only, another ASCII-compatible encoding that DesignOptPy knows.
//! 3. Sheets. Each `table:table` element of `content.xml` is one sheet, in document order, named by
//!    `table:name`. A sheet without a name or with an empty name, two sheets with one name, a table inside a
//!    table, more than `max_sheets` sheets, and a file without a sheet are errors.
//! 4. Positions. Every `table:table-row` element of a sheet, also inside row groups and header rows, advances the
//!    row position by `table:number-rows-repeated` (default 1). Every `table:table-cell` and
//!    `table:covered-table-cell` element of a row advances the column position by
//!    `table:number-columns-repeated` (default 1). A repeat count is a text of 1 to 4,300 ASCII digits with a
//!    value of at least 1, so `+2`, ` 2`, and `0` are invalid. A long valid count saturates, and the grid rule
//!    then rejects an occupied cell at a saturated position.
//! 5. Occupied cells. A cell element is occupied when it has `office:value-type`, `office:value`,
//!    `office:string-value`, `office:date-value`, `office:time-value`, `office:boolean-value`, or
//!    `table:formula`. Other cells, also styled ones, are blank.
//! 6. Extent. The extent of a sheet is `1 +` the last row and `1 +` the last column of an occupied position,
//!    repeats included, counted from cell A1; both are 0 without an occupied cell.
//! 7. Grid and limits. At each occupied cell, a position at zero-based row 1,048,576 or column 16,384 or later
//!    fails first, whatever the limits are, because the parser would drop it with a log warning only. Then the
//!    sheet extent must meet `max_rows` and `max_columns` (`worksheet dimensions exceed workbook limits`), and
//!    the sum of the sheet rectangles must meet `max_cells` (`workbook sheets exceed max_cells together`).
//! 8. Text. The text of an occupied cell is the unescaped `office:string-value` when present. For
//!    `office:value-type="string"` without it, the text is the decoded character data outside
//!    `office:annotation` elements, plus `text:c` (default 1) spaces for each `text:s`, plus one line feed for
//!    each `text:p` after the first. Each cell text must meet `max_text_bytes` UTF-8 bytes
//!    (`workbook text exceeds its byte limit`). The total over all sheets, each cell counted once per repeated
//!    position, must meet `zip.max_total_bytes` (`workbook text exceeds zip.max_total_bytes`). The total also
//!    counts each `table:formula` text once per position, because the parser keeps a copy for every position.
//! 9. Error cells. An occupied cell with `calcext:value-type="error"` is an error cell at each repeated position.
//!    OpenDocument has no error value type. A program that saves an error result writes it as text with this
//!    extension attribute.
//! 10. Values. After the preflight, calamine parses the same bytes. Its sheet names must equal the preflight
//!     names in order. A float, percentage, or currency cell gives `Number`, a Boolean `Bool`, a date or time
//!     `DateTime` (the ISO text), nonempty text `Text` (with the marker rule of XLSX), and a blank cell, an empty
//!     text, or a formula without a saved result `Empty`. An error cell gives `Error` with the text that
//!     DesignOptPy writes for its parser value: a text as it is, also empty text; a number in the Python form,
//!     such as `1.0` or `1e+16`; a Boolean as `True` or `False`; a date or time value in the Python form of the
//!     converted date or time, such as `2024-01-02 03:04:05` for `2024-01-02T03:04:05` and `03:04:05` for
//!     `PT03H04M05S` (see `python_date_time_text`). An error cell of a decoded row beyond the parser grid gives
//!     `Error("")`, so it never reads as blank. A parser failure gives `Io("parse ODS workbook: ...")`.
//! 11. Fills (only when a reader asks for the fills of one sheet). The `style:style` elements with
//!     `style:family="table-cell"` of `office:automatic-styles` in `content.xml` come first, then those of
//!     `office:styles` and `office:automatic-styles` in the optional `styles.xml`; the first definition of a name
//!     wins. A cell with `table:style-name` follows the `style:parent-style-name` chain until a style holds
//!     `fo:background-color` on its `style:table-cell-properties` child. `#` with six hexadecimal digits in any
//!     letter case is the fill; `transparent` or another value is no fill. A missing name, a cycle, or more than
//!     16 styles in the chain give no fill. A position gets a fill only inside the sheet extent. Column default
//!     styles, row styles, conditional formats, and default styles are not resolved, as the XLSX fill reader does
//!     not resolve their counterparts.
//!
//! The scan compares qualified names, such as `table:table-row` and `table:name`, because calamine compares the
//! raw names too. DesignOptPy applies the same rules with the same messages to the same files. It counts text in
//! characters, where this reader counts UTF-8 bytes. Its XML parser (Expat) can also decode a part in another
//! encoding, such as UTF-16, or a part with bytes above 127 that declares ISO-8859-1; this reader reads every part
//! as UTF-8 and rejects such a part as not well-formed. A part of ASCII bytes reads as the same text in every
//! ASCII-compatible encoding, so such a part may declare one of them, such as `UTF8`, `US-ASCII`, or `ISO-8859-1`.
//!
//! Theory: the repeat attributes compress a grid, so a short file can describe a very large one, and a `text:s`
//! element can describe a very long text. Only a scan of the XML can bound what the parser builds. The set of
//! occupied cells holds every cell that calamine stores, so the bounds of the scan hold for the parser result.
//! The scan counts positions without the parser caps, so no reader returns a silently truncated sheet. A
//! namespace-resolving scan would let a prefix bound to another URI hide a sheet that the parser still builds,
//! which is why the scan compares the qualified names. Limit: formulas are not recalculated; a formula cell gives
//! the result that the program saved.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::bounded_zip::{checked_zip, is_unreadable_archive, read_bounded};
use crate::workbook::{
    CellFills, CellValue, DecodedTotals, Sheet, WorkbookLimits, add_decoded_grid, add_decoded_text,
    decode_text,
};
use crate::xml_syntax;
use crate::{DesignOptError, Result, invalid, io_error};
use calamine::{Data, Ods, Reader};
use quick_xml::events::{BytesRef, BytesStart, Event};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::Path;

/// The exact bytes of the `mimetype` member of an OpenDocument spreadsheet.
const MEDIA_TYPE: &[u8] = b"application/vnd.oasis.opendocument.spreadsheet";
/// The manifest member, which lists the members and any encryption.
const MANIFEST: &str = "META-INF/manifest.xml";
/// The content member, which holds the sheets and the automatic styles.
const CONTENT: &str = "content.xml";
/// The optional styles member, which holds the common styles.
const STYLES: &str = "styles.xml";
/// Zero-based row bound of the parser grid. The parser drops positions at or beyond it.
const GRID_ROWS: usize = 1_048_576;
/// Zero-based column bound of the parser grid. The parser drops positions at or beyond it.
const GRID_COLUMNS: usize = 16_384;
/// The cell attributes that make the parser store a cell. A cell with none of them is blank.
const OCCUPYING_ATTRIBUTES: [&[u8]; 7] = [
    b"office:value-type",
    b"office:value",
    b"office:string-value",
    b"office:date-value",
    b"office:time-value",
    b"office:boolean-value",
    b"table:formula",
];
/// The longest parent chain of one cell style that the fill resolution follows.
const MAXIMUM_STYLE_CHAIN: usize = 16;
/// The longest repeat or space count text, in digits. DesignOptPy cannot convert a longer decimal text.
const MAXIMUM_COUNT_DIGITS: usize = 4_300;

/// The preflight record of one sheet.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScannedSheet {
    /// The sheet name, from `table:name`.
    pub(crate) name: String,
    /// Rows of the sheet extent from cell A1; 0 without an occupied cell.
    pub(crate) rows: usize,
    /// Columns of the sheet extent from cell A1; 0 without an occupied cell.
    pub(crate) columns: usize,
    /// Zero-based `(row, column)` positions of the error cells.
    pub(crate) errors: BTreeSet<(usize, usize)>,
}

/// The result of one preflight: the sheet records in document order and the fills of the requested sheet.
#[derive(Clone, Debug)]
pub(crate) struct Scan {
    /// One record per sheet, in document order.
    pub(crate) sheets: Vec<ScannedSheet>,
    /// The resolved fills of the requested sheet, or `None` when no sheet was requested or it does not exist.
    fills: Option<CellFills>,
}

impl Scan {
    /// Return the fills of the sheet named `sheet`, the sheet that the preflight resolved.
    ///
    /// Input: the name passed to `preflight`. Output: the fill map, keyed by zero-based `(row, column)`.
    /// Errors: `InvalidInput("missing worksheet: <sheet>")` when the workbook has no such sheet, as for XLSX.
    pub(crate) fn into_fills(self, sheet: &str) -> Result<CellFills> {
        self.fills
            .ok_or_else(|| invalid(format!("missing worksheet: {sheet}")))
    }
}

/// Return the shared error for bytes that are not a readable ZIP archive.
fn unreadable() -> DesignOptError {
    invalid("the .ods workbook is not a readable ZIP archive")
}

/// Replace an archive-reading error with the shared unreadable-archive message, and keep a limit error.
fn archive_error(error: DesignOptError) -> DesignOptError {
    if is_unreadable_archive(&error) {
        unreadable()
    } else {
        error
    }
}

/// Return the shared error for an XML part that is not well-formed.
fn malformed(member: &str) -> DesignOptError {
    invalid(format!(
        "the .ods workbook member {member} is not well-formed XML"
    ))
}

/// Validate the limits, read the bounded file once, and run the preflight on its bytes.
///
/// Inputs: the `.ods` path, the limits, and the sheet whose fills the caller needs, if any.
/// Output: the file bytes for `decode_sheets` and the preflight result.
/// Errors: invalid limits; `Io("open ODS workbook: ...")` when the file cannot be opened or read; the file-size
/// limit; and every preflight error of the module documentation.
pub(crate) fn read_checked(
    path: &Path,
    limits: &WorkbookLimits,
    fill_sheet: Option<&str>,
) -> Result<(Vec<u8>, Scan)> {
    limits.validate()?;
    let file = std::fs::File::open(path).map_err(|e| io_error("open ODS workbook", e))?;
    let bytes = read_bounded(file, limits.zip.max_file_bytes)?;
    let scan = preflight(&bytes, limits, fill_sheet)?;
    Ok((bytes, scan))
}

/// The archive members that the reader parses, kept from the bounded expansion of every entry.
#[derive(Default)]
struct Members {
    /// The `mimetype` member.
    mimetype: Option<Vec<u8>>,
    /// The `META-INF/manifest.xml` member.
    manifest: Option<Vec<u8>>,
    /// The `content.xml` member.
    content: Option<Vec<u8>>,
    /// The optional `styles.xml` member.
    styles: Option<Vec<u8>>,
}

/// Apply the ZIP checks, expand every entry within its limits, and keep the members that the reader parses.
///
/// Input: the file bytes and the limits. Output: the kept members.
/// Errors: the ZIP limit errors of `checked_zip` and `read_bounded`; the unreadable-archive message for
/// data that the ZIP library cannot open or inflate, or for an entry whose length differs from its declaration;
/// `expanded workbook exceeds its byte limit` for the sum of the expanded entries.
fn archive_members(bytes: &[u8], limits: &WorkbookLimits) -> Result<Members> {
    let mut zip = checked_zip(bytes, &limits.zip).map_err(archive_error)?;
    let mut members = Members::default();
    let mut expanded = 0usize;
    for index in 0..zip.len() {
        let entry = zip.by_index(index).map_err(|_| unreadable())?;
        let name = entry.name().map_err(|_| unreadable())?.into_owned();
        let declared = usize::try_from(entry.size()).map_err(|_| unreadable())?;
        let data = read_bounded(entry, limits.zip.max_entry_bytes).map_err(archive_error)?;
        if data.len() != declared {
            return Err(unreadable());
        }
        expanded = expanded
            .checked_add(data.len())
            .ok_or_else(|| invalid("expanded workbook length overflow"))?;
        if expanded > limits.zip.max_total_bytes {
            return Err(invalid("expanded workbook exceeds its byte limit"));
        }
        match name.as_str() {
            "mimetype" => members.mimetype = Some(data),
            MANIFEST => members.manifest = Some(data),
            CONTENT => members.content = Some(data),
            STYLES => members.styles = Some(data),
            _ => {}
        }
    }
    Ok(members)
}

/// Check an OpenDocument spreadsheet before the parser builds its cells, and resolve the fills of one sheet.
///
/// Inputs: the complete file bytes, the limits, and the name of the sheet whose fills to resolve, if any.
/// Output: one record per sheet in document order, and the fills of `fill_sheet` when that sheet exists.
/// Errors: every check of the module documentation, in that order, as `InvalidInput` with the messages
/// shared with DesignOptPy. `styles.xml` is parsed only when the requested sheet exists, as in DesignOptPy.
pub(crate) fn preflight(
    bytes: &[u8],
    limits: &WorkbookLimits,
    fill_sheet: Option<&str>,
) -> Result<Scan> {
    let members = archive_members(bytes, limits)?;
    if members.mimetype.as_deref() != Some(MEDIA_TYPE) {
        return Err(invalid(
            "an .ods workbook must declare the media type \
             application/vnd.oasis.opendocument.spreadsheet in its mimetype member",
        ));
    }
    let manifest = members
        .manifest
        .ok_or_else(|| invalid(format!("the .ods workbook has no {MANIFEST} member")))?;
    let content = members
        .content
        .ok_or_else(|| invalid(format!("the .ods workbook has no {CONTENT} member")))?;
    if manifest_is_encrypted(&manifest)? {
        return Err(invalid(
            "the .ods workbook is encrypted; save it without a password",
        ));
    }
    let mut scan = ContentScan::new(limits, fill_sheet);
    scan.run(&content)?;
    if scan.sheets.is_empty() {
        return Err(invalid("the .ods workbook has no sheet"));
    }
    let fills = match scan.fill_runs.take() {
        Some((runs, extent)) => {
            if let Some(styles) = &members.styles {
                // A name of content.xml wins, so the common styles only add new names.
                collect_styles(styles, &mut scan.cell_styles)?;
            }
            Some(resolved_fills(&runs, &scan.cell_styles, extent))
        }
        None => None,
    };
    Ok(Scan {
        sheets: scan.sheets,
        fills,
    })
}

/// The byte order mark that a UTF-8 part may start with.
const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";

/// A streaming reader of one XML member that rejects every part that is not well-formed XML 1.0.
///
/// quick-xml splits the part into pieces of markup and matches the end tags. This reader checks the raw text of
/// each piece with the rules of `crate::xml_syntax` before it returns the piece, and checks their order: one root
/// element with only white space, comments, and processing instructions outside it, and the XML declaration only
/// at the start. The checks run piece by piece in document order, as the parser of DesignOptPy runs, so a scan
/// error before a syntax error is reported first in both readers.
struct Part<'a> {
    /// The quick-xml reader over `bytes`.
    reader: quick_xml::Reader<&'a [u8]>,
    /// The member bytes after an optional byte order mark. Reader positions index into them.
    bytes: &'a [u8],
    /// The member name, for the messages.
    member: &'static str,
    /// The count of open elements.
    depth: usize,
    /// Whether the root element occurred, so that an empty document and a second root element fail.
    seen_element: bool,
    /// Whether a piece occurred, so that an XML declaration after the start fails.
    started: bool,
}

impl<'a> Part<'a> {
    /// Start a reader of one member. A leading UTF-8 byte order mark is skipped.
    ///
    /// Inputs: the member bytes and its name. Output: the reader.
    fn new(bytes: &'a [u8], member: &'static str) -> Self {
        let bytes = bytes.strip_prefix(UTF8_BOM).unwrap_or(bytes);
        Self {
            reader: quick_xml::Reader::from_reader(bytes),
            bytes,
            member,
            depth: 0,
            seen_element: false,
            started: false,
        }
    }

    /// Return the current byte position in `bytes`.
    fn position(&self) -> usize {
        usize::try_from(self.reader.buffer_position()).unwrap_or(self.bytes.len())
    }

    /// Return the error for a piece at byte `start` that quick-xml rejects or that declares a document type.
    ///
    /// Output: the document-type message when a document type declaration with a valid head starts there before
    /// the root element, because DesignOptPy rejects the declaration as soon as it reads its `[` or `>`; the
    /// not-well-formed message otherwise.
    fn failure(&self, start: usize) -> DesignOptError {
        let rest = &self.bytes[start.min(self.bytes.len())..];
        let rest = match std::str::from_utf8(rest) {
            Ok(text) => text,
            Err(error) => std::str::from_utf8(&rest[..error.valid_up_to()]).unwrap_or_default(),
        };
        if !self.seen_element && xml_syntax::doctype_head_is_well_formed(rest) {
            invalid(format!(
                "the .ods workbook member {} declares a document type, which the reader rejects",
                self.member
            ))
        } else {
            malformed(self.member)
        }
    }

    /// Return the next XML event after the checks of one piece.
    ///
    /// Output: the event; `Eof` only after the root element has closed.
    /// Errors: the document-type message for a document type declaration before the root element; the
    /// not-well-formed message for a quick-xml error, text that is not UTF-8 or holds a character that XML 1.0
    /// excludes, a piece that breaks a rule of `crate::xml_syntax`, an XML declaration after the start, a second
    /// root element, text other than white space, a reference, or character data outside the root element, and an
    /// unclosed element or no element at the end.
    fn next(&mut self) -> Result<Event<'a>> {
        let start = self.position();
        let event = self.reader.read_event().map_err(|_| self.failure(start))?;
        if matches!(event, Event::DocType(_)) {
            return Err(self.failure(start));
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.position()])
            .map_err(|_| malformed(self.member))?;
        if !raw.chars().all(xml_syntax::is_xml_character) {
            return Err(malformed(self.member));
        }
        let first = !std::mem::replace(&mut self.started, true);
        let outside = self.depth == 0;
        let well_formed = match &event {
            Event::Decl(_) => {
                first && xml_syntax::declaration_is_well_formed(raw, self.bytes.is_ascii())
            }
            Event::PI(_) => xml_syntax::processing_instruction_is_well_formed(raw),
            Event::Comment(_) => xml_syntax::comment_is_well_formed(raw),
            Event::Start(_) | Event::Empty(_) => {
                let root_again = outside && self.seen_element;
                self.seen_element = true;
                !root_again && xml_syntax::tag_is_well_formed(raw)
            }
            Event::End(_) => xml_syntax::end_tag_is_well_formed(raw),
            Event::Text(_) if outside => raw.bytes().all(xml_syntax::is_space),
            Event::Text(_) => xml_syntax::text_is_well_formed(raw),
            Event::CData(_) => !outside,
            Event::GeneralRef(_) => {
                !outside && xml_syntax::reference_length(&raw[1..raw.len() - 1]).is_some()
            }
            Event::Eof => self.depth == 0 && self.seen_element,
            // A document type declaration has returned its error above.
            Event::DocType(_) => false,
        };
        if !well_formed {
            return Err(malformed(self.member));
        }
        match &event {
            Event::Start(_) => self.depth += 1,
            // quick-xml rejects an end tag without a start tag, so the depth is positive here.
            Event::End(_) => self.depth = self.depth.saturating_sub(1),
            _ => {}
        }
        Ok(event)
    }

    /// Return the UTF-8 byte length of a general reference that `next` returned.
    ///
    /// Input: a `&name;` or `&#n;` reference. Output: the length of its character, or of a predefined entity.
    /// Errors: the not-well-formed message, which `next` has already excluded.
    fn reference_length(&self, reference: &BytesRef<'_>) -> Result<usize> {
        reference
            .decode()
            .ok()
            .and_then(|text| xml_syntax::reference_length(&text))
            .ok_or_else(|| malformed(self.member))
    }

    /// Return the unescaped value of the attribute with the qualified name `name`, or `None`.
    ///
    /// Inputs: an element of this member and a qualified attribute name, such as `table:name`.
    /// Errors: the not-well-formed message for a malformed attribute or an undefined entity in its value.
    fn attribute<'t>(&self, tag: &'t BytesStart<'_>, name: &[u8]) -> Result<Option<Cow<'t, str>>> {
        for attribute in tag.attributes() {
            let attribute = attribute.map_err(|_| malformed(self.member))?;
            if attribute.key.as_ref() == name {
                return attribute
                    .unescape_value()
                    .map(Some)
                    .map_err(|_| malformed(self.member));
            }
        }
        Ok(None)
    }
}

/// Return whether the manifest holds a `manifest:encryption-data` element. The whole part is read first.
///
/// Input: the manifest bytes. Output: true for a password-protected package.
/// Errors: the document-type and not-well-formed messages of `Part`.
fn manifest_is_encrypted(manifest: &[u8]) -> Result<bool> {
    let mut part = Part::new(manifest, MANIFEST);
    let mut encrypted = false;
    loop {
        match part.next()? {
            Event::Start(tag) | Event::Empty(tag)
                if tag.name().as_ref() == b"manifest:encryption-data" =>
            {
                encrypted = true;
            }
            Event::Eof => return Ok(encrypted),
            _ => {}
        }
    }
}

/// Return a repeat or space count attribute, 1 when it is absent.
///
/// Inputs: the unescaped attribute text, if present, and its qualified name for the message.
/// Output: the count, at least 1; a value above `usize::MAX` saturates.
/// Errors: `the .ods workbook has an invalid <name> value '<text>'` for text that is not 1 to 4,300 ASCII
/// digits, or for the value 0.
fn decimal_count(text: Option<&str>, name: &str) -> Result<usize> {
    let Some(text) = text else {
        return Ok(1);
    };
    let digits = !text.is_empty()
        && text.len() <= MAXIMUM_COUNT_DIGITS
        && text.bytes().all(|byte| byte.is_ascii_digit());
    let count = if digits {
        text.bytes().fold(0usize, |count, digit| {
            count
                .saturating_mul(10)
                .saturating_add(usize::from(digit - b'0'))
        })
    } else {
        0
    };
    if count == 0 {
        return Err(invalid(format!(
            "the .ods workbook has an invalid {name} value '{text}'"
        )));
    }
    Ok(count)
}

/// The parent name and the background text of each table-cell style, keyed by style name.
type CellStyles = BTreeMap<String, (Option<String>, Option<String>)>;

/// A streaming collector of the table-cell styles of one XML part.
struct StyleCollector {
    /// True also collects the common styles of `office:styles`.
    include_common: bool,
    /// The count of open style sections.
    section_depth: usize,
    /// The name and the parent name of the open table-cell style.
    style: Option<(String, Option<String>)>,
    /// The background text of the open table-cell style.
    background: Option<String>,
}

impl StyleCollector {
    /// Start a collector. `include_common` also collects `office:styles`, besides `office:automatic-styles`.
    fn new(include_common: bool) -> Self {
        Self {
            include_common,
            section_depth: 0,
            style: None,
            background: None,
        }
    }

    /// Return whether `name` is a style section that this collector reads.
    fn is_section(&self, name: &[u8]) -> bool {
        name == b"office:automatic-styles" || (self.include_common && name == b"office:styles")
    }

    /// Open a style section, a table-cell style, or its cell properties.
    ///
    /// Inputs: the element and its part (for the attribute errors).
    /// Errors: the attribute errors of `Part::attribute`.
    fn start(&mut self, part: &Part<'_>, tag: &BytesStart<'_>) -> Result<()> {
        let name = tag.name();
        let name = name.as_ref();
        if self.is_section(name) {
            self.section_depth += 1;
        } else if self.section_depth > 0 && name == b"style:style" {
            if part.attribute(tag, b"style:family")?.as_deref() == Some("table-cell") {
                // A table-cell style without a name records nothing.
                let style = part.attribute(tag, b"style:name")?.map(Cow::into_owned);
                let parent = part
                    .attribute(tag, b"style:parent-style-name")?
                    .map(Cow::into_owned);
                self.style = style.map(|style| (style, parent));
                self.background = None;
            }
        } else if self.style.is_some()
            && name == b"style:table-cell-properties"
            && let Some(background) = part.attribute(tag, b"fo:background-color")?
        {
            self.background = Some(background.into_owned());
        }
        Ok(())
    }

    /// Store a completed table-cell style, keeping an earlier definition of its name, or close a section.
    fn end(&mut self, name: &[u8], styles: &mut CellStyles) {
        if self.is_section(name) {
            self.section_depth = self.section_depth.saturating_sub(1);
        } else if name == b"style:style"
            && let Some((style, parent)) = self.style.take()
        {
            styles
                .entry(style)
                .or_insert((parent, self.background.take()));
        }
    }
}

/// Collect the common and automatic table-cell styles of `styles.xml` into `styles`, keeping existing names.
///
/// Inputs: the `styles.xml` bytes and the styles of `content.xml`.
/// Errors: the document-type and not-well-formed messages of `Part`.
fn collect_styles(bytes: &[u8], styles: &mut CellStyles) -> Result<()> {
    let mut part = Part::new(bytes, STYLES);
    let mut collector = StyleCollector::new(true);
    loop {
        match part.next()? {
            Event::Start(tag) => collector.start(&part, &tag)?,
            Event::Empty(tag) => {
                collector.start(&part, &tag)?;
                collector.end(tag.name().as_ref(), styles);
            }
            Event::End(tag) => collector.end(tag.name().as_ref(), styles),
            Event::Eof => return Ok(()),
            _ => {}
        }
    }
}

/// Return the fill of `#` and six hexadecimal digits in any letter case, or `None` for any other text.
fn fill_color(text: &str) -> Option<[u8; 3]> {
    let digits = text.strip_prefix('#')?;
    if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let channel = |index: usize| u8::from_str_radix(&digits[index..index + 2], 16).ok();
    Some([channel(0)?, channel(2)?, channel(4)?])
}

/// Resolve the background fill of one cell style through its parent chain.
///
/// Inputs: the style name of a cell and the collected styles.
/// Output: the fill of the first style of the chain that holds a background, or `None`: that background is
/// `transparent` or another text, a name is missing or repeated (a cycle), or the chain holds more than 16 styles.
fn style_fill(name: &str, styles: &CellStyles) -> Option<[u8; 3]> {
    let mut visited = BTreeSet::new();
    let mut current = Some(name);
    while let Some(style) = current {
        if visited.contains(style) || visited.len() == MAXIMUM_STYLE_CHAIN {
            return None;
        }
        let (parent, background) = styles.get(style)?;
        visited.insert(style);
        if let Some(background) = background {
            return fill_color(background);
        }
        current = parent.as_deref();
    }
    None
}

/// One styled cell element of the requested sheet.
#[derive(Clone, Debug)]
struct StyleRun {
    /// Zero-based first row.
    first_row: usize,
    /// Row repeat count.
    rows: usize,
    /// Zero-based first column.
    first_column: usize,
    /// Column repeat count.
    columns: usize,
    /// The `table:style-name` value.
    style: String,
}

/// Resolve the style runs of one sheet into the fill of each position inside its extent.
///
/// Inputs: the runs in document order, the collected styles, and the `(rows, columns)` extent.
/// Output: one entry per filled position inside the extent, keyed by zero-based `(row, column)`.
fn resolved_fills(runs: &[StyleRun], styles: &CellStyles, extent: (usize, usize)) -> CellFills {
    let mut resolved: BTreeMap<&str, Option<[u8; 3]>> = BTreeMap::new();
    let mut fills = CellFills::new();
    for run in runs {
        let stop_row = run.first_row.saturating_add(run.rows).min(extent.0);
        let stop_column = run.first_column.saturating_add(run.columns).min(extent.1);
        if run.first_row >= stop_row || run.first_column >= stop_column {
            continue;
        }
        let color = *resolved
            .entry(run.style.as_str())
            .or_insert_with(|| style_fill(&run.style, styles));
        if let Some(color) = color {
            for row in run.first_row..stop_row {
                for column in run.first_column..stop_column {
                    fills.insert((row, column), color);
                }
            }
        }
    }
    fills
}

/// The scan state of one open cell element.
struct CellScan {
    /// Element depth of the cell.
    depth: usize,
    /// Zero-based first column.
    start: usize,
    /// Column repeat count.
    columns: usize,
    /// True when the cell text is its character data, which the scan measures.
    measuring: bool,
    /// The count of open annotations inside a measured cell.
    annotation_depth: usize,
    /// The count of paragraphs inside a measured cell.
    paragraphs: usize,
    /// The UTF-8 byte length of the cell text so far.
    text: usize,
}

/// The scan state of one open sheet.
struct SheetScan {
    /// The sheet name.
    name: String,
    /// Element depth of the `table:table` element.
    table_depth: usize,
    /// Zero-based row position after the last completed row element.
    row_position: usize,
    /// Zero-based first row of the open row element.
    row_start: usize,
    /// Row repeat count of the open row element.
    row_repeat: usize,
    /// Element depth of the open row element, or `None` outside a row.
    row_depth: Option<usize>,
    /// Zero-based column position in the open row.
    column: usize,
    /// The open cell element.
    cell: Option<CellScan>,
    /// Rows of the extent so far.
    rows: usize,
    /// Columns of the extent so far.
    columns: usize,
    /// Zero-based error positions.
    errors: BTreeSet<(usize, usize)>,
    /// Styled cell elements, recorded only for the requested fill sheet.
    runs: Option<Vec<StyleRun>>,
}

/// The attributes of one cell element that the scan uses.
#[derive(Default)]
struct CellAttributes<'t> {
    /// `table:number-columns-repeated`.
    repeat: Option<Cow<'t, str>>,
    /// True when one occupying attribute is present.
    occupied: bool,
    /// True for `office:value-type="string"`.
    string_type: bool,
    /// UTF-8 length of `table:formula`.
    formula: Option<usize>,
    /// True for `calcext:value-type="error"`.
    error: bool,
    /// UTF-8 length of `office:string-value`.
    string_value: Option<usize>,
    /// `table:style-name`.
    style: Option<Cow<'t, str>>,
}

impl<'t> CellAttributes<'t> {
    /// Read the attributes of one cell element in one pass.
    ///
    /// Errors: the attribute errors of `Part::attribute`.
    fn read(part: &Part<'_>, tag: &'t BytesStart<'_>) -> Result<Self> {
        let mut found = Self::default();
        for attribute in tag.attributes() {
            let attribute = attribute.map_err(|_| malformed(part.member))?;
            let key = attribute.key.as_ref();
            found.occupied |= OCCUPYING_ATTRIBUTES.contains(&key);
            let value = || {
                attribute
                    .unescape_value()
                    .map_err(|_| malformed(part.member))
            };
            match key {
                b"table:number-columns-repeated" => found.repeat = Some(value()?),
                b"office:value-type" => found.string_type = value()? == "string",
                b"table:formula" => found.formula = Some(value()?.len()),
                b"calcext:value-type" => found.error = value()? == "error",
                b"office:string-value" => found.string_value = Some(value()?.len()),
                b"table:style-name" => found.style = Some(value()?),
                _ => {}
            }
        }
        Ok(found)
    }
}

/// The streaming scan of `content.xml`.
struct ContentScan<'l> {
    /// The limits that the scan enforces.
    limits: &'l WorkbookLimits,
    /// The sheet whose styled cells the scan records.
    fill_sheet: Option<&'l str>,
    /// The collector of the automatic styles, present only when a fill sheet is requested.
    styles: Option<StyleCollector>,
    /// The collected table-cell styles.
    cell_styles: CellStyles,
    /// The completed sheets.
    sheets: Vec<ScannedSheet>,
    /// The runs and the extent of the requested sheet, once it is complete.
    fill_runs: Option<(Vec<StyleRun>, (usize, usize))>,
    /// The names of the sheets seen so far.
    names: BTreeSet<String>,
    /// The sum of the rectangles of the completed sheets.
    completed_cells: usize,
    /// The text total over all sheets, in UTF-8 bytes.
    text_total: usize,
    /// The count of open elements.
    depth: usize,
    /// The open sheet.
    sheet: Option<SheetScan>,
}

impl<'l> ContentScan<'l> {
    /// Start a scan with its limits and the sheet whose fills are needed.
    fn new(limits: &'l WorkbookLimits, fill_sheet: Option<&'l str>) -> Self {
        Self {
            limits,
            fill_sheet,
            styles: fill_sheet.map(|_| StyleCollector::new(false)),
            cell_styles: CellStyles::new(),
            sheets: Vec::new(),
            fill_runs: None,
            names: BTreeSet::new(),
            completed_cells: 0,
            text_total: 0,
            depth: 0,
            sheet: None,
        }
    }

    /// Scan the whole `content.xml` part.
    ///
    /// Errors: the first violation of the module rules, before the scan reads further.
    fn run(&mut self, content: &[u8]) -> Result<()> {
        let mut part = Part::new(content, CONTENT);
        loop {
            match part.next()? {
                Event::Start(tag) => self.start(&part, &tag)?,
                Event::Empty(tag) => {
                    self.start(&part, &tag)?;
                    self.end(tag.name().as_ref())?;
                }
                Event::End(tag) => self.end(tag.name().as_ref())?,
                Event::Text(text) if self.measuring() => {
                    let text = text.xml10_content().map_err(|_| malformed(CONTENT))?;
                    self.add_text(text.len())?;
                }
                Event::CData(text) if self.measuring() => {
                    let text = text.xml10_content().map_err(|_| malformed(CONTENT))?;
                    self.add_text(text.len())?;
                }
                Event::GeneralRef(reference) if self.measuring() => {
                    let length = part.reference_length(&reference)?;
                    self.add_text(length)?;
                }
                Event::Eof => return Ok(()),
                _ => {}
            }
        }
    }

    /// Return whether character data now belongs to a measured cell text, outside its annotations.
    fn measuring(&self) -> bool {
        self.sheet
            .as_ref()
            .and_then(|sheet| sheet.cell.as_ref())
            .is_some_and(|cell| cell.measuring && cell.annotation_depth == 0)
    }

    /// Add bytes to the text of the measured cell and check the per-cell limit.
    fn add_text(&mut self, length: usize) -> Result<()> {
        let limit = self.limits.max_text_bytes;
        if let Some(cell) = self.sheet.as_mut().and_then(|sheet| sheet.cell.as_mut()) {
            cell.text = cell.text.saturating_add(length);
            if cell.text > limit {
                return Err(invalid("workbook text exceeds its byte limit"));
            }
        }
        Ok(())
    }

    /// Add bytes of all repeated positions to the workbook text total and check its limit.
    fn add_total(&mut self, length: usize) -> Result<()> {
        self.text_total = self.text_total.saturating_add(length);
        if self.text_total > self.limits.zip.max_total_bytes {
            return Err(invalid("workbook text exceeds zip.max_total_bytes"));
        }
        Ok(())
    }

    /// Handle one start element.
    ///
    /// Errors: the sheet, repeat, grid, limit, text, and attribute rules.
    fn start(&mut self, part: &Part<'_>, tag: &BytesStart<'_>) -> Result<()> {
        self.depth += 1;
        if self.sheet.is_none()
            && let Some(styles) = &mut self.styles
        {
            styles.start(part, tag)?;
        }
        let name = tag.name();
        let name = name.as_ref();
        if name == b"table:table" {
            return self.start_sheet(part, tag);
        }
        let depth = self.depth;
        let Some(sheet) = &mut self.sheet else {
            return Ok(());
        };
        if let Some(cell) = &mut sheet.cell {
            if !cell.measuring {
                return Ok(());
            }
            if name == b"office:annotation" {
                cell.annotation_depth += 1;
            } else if cell.annotation_depth == 0 && name == b"text:p" {
                cell.paragraphs += 1;
                if cell.paragraphs > 1 {
                    self.add_text(1)?;
                }
            } else if cell.annotation_depth == 0 && name == b"text:s" {
                let spaces = decimal_count(part.attribute(tag, b"text:c")?.as_deref(), "text:c")?;
                self.add_text(spaces)?;
            }
            return Ok(());
        }
        if name == b"table:table-row" {
            if sheet.row_depth.is_none() {
                sheet.row_depth = Some(depth);
                sheet.row_start = sheet.row_position;
                sheet.row_repeat = decimal_count(
                    part.attribute(tag, b"table:number-rows-repeated")?
                        .as_deref(),
                    "table:number-rows-repeated",
                )?;
                sheet.column = 0;
            }
        } else if (name == b"table:table-cell" || name == b"table:covered-table-cell")
            && sheet.row_depth.is_some()
        {
            self.start_cell(part, tag)?;
        }
        Ok(())
    }

    /// Begin one sheet after the nesting, name, and count checks.
    fn start_sheet(&mut self, part: &Part<'_>, tag: &BytesStart<'_>) -> Result<()> {
        if self.sheet.is_some() {
            return Err(invalid(
                "the .ods workbook has a table inside a table; the reader supports plain sheets only",
            ));
        }
        let name = part
            .attribute(tag, b"table:name")?
            .filter(|name| !name.is_empty())
            .ok_or_else(|| invalid("the .ods workbook has a sheet without a name"))?
            .into_owned();
        if !self.names.insert(name.clone()) {
            return Err(invalid(format!(
                "the .ods workbook has two sheets named '{name}'"
            )));
        }
        if self.names.len() > self.limits.max_sheets {
            return Err(invalid("workbook sheet count exceeds its limit"));
        }
        let runs = (self.fill_sheet == Some(name.as_str())).then(Vec::new);
        self.sheet = Some(SheetScan {
            name,
            table_depth: self.depth,
            row_position: 0,
            row_start: 0,
            row_repeat: 1,
            row_depth: None,
            column: 0,
            cell: None,
            rows: 0,
            columns: 0,
            errors: BTreeSet::new(),
            runs,
        });
        Ok(())
    }

    /// Count one cell element of a row: its repeats, occupancy, grid and limit checks, text, and error positions.
    fn start_cell(&mut self, part: &Part<'_>, tag: &BytesStart<'_>) -> Result<()> {
        let attributes = CellAttributes::read(part, tag)?;
        let columns = decimal_count(
            attributes.repeat.as_deref(),
            "table:number-columns-repeated",
        )?;
        let completed_cells = self.completed_cells;
        let limits = self.limits;
        let depth = self.depth;
        let sheet = self
            .sheet
            .as_mut()
            .expect("a cell starts inside an open sheet");
        let start = sheet.column;
        let row_start = sheet.row_start;
        let row_repeat = sheet.row_repeat;
        if let (Some(runs), Some(style)) = (&mut sheet.runs, &attributes.style) {
            runs.push(StyleRun {
                first_row: row_start,
                rows: row_repeat,
                first_column: start,
                columns,
                style: style.clone().into_owned(),
            });
        }
        let mut cell = CellScan {
            depth,
            start,
            columns,
            measuring: false,
            annotation_depth: 0,
            paragraphs: 0,
            text: 0,
        };
        if !attributes.occupied {
            sheet.cell = Some(cell);
            return Ok(());
        }
        occupy(sheet, start, columns, completed_cells, limits)?;
        if attributes.error {
            // The occupied rectangle fits the limits, so the position count is bounded by max_cells.
            for row in row_start..row_start + row_repeat {
                for column in start..start + columns {
                    sheet.errors.insert((row, column));
                }
            }
        }
        let positions = row_repeat.saturating_mul(columns);
        let string_value = attributes.string_value;
        cell.measuring = string_value.is_none() && attributes.string_type;
        sheet.cell = Some(cell);
        if let Some(length) = attributes.formula {
            // The parser keeps a copy of the formula text for every position.
            self.add_total(length.saturating_mul(positions))?;
        }
        if let Some(length) = string_value {
            self.add_text(length)?;
            self.add_total(length.saturating_mul(positions))?;
        }
        Ok(())
    }

    /// Handle one end element.
    ///
    /// Errors: the text-total limit of a measured cell.
    fn end(&mut self, name: &[u8]) -> Result<()> {
        let depth = self.depth;
        self.depth = self.depth.saturating_sub(1);
        let Some(sheet) = &mut self.sheet else {
            if let Some(styles) = &mut self.styles {
                styles.end(name, &mut self.cell_styles);
            }
            return Ok(());
        };
        if let Some(cell) = &mut sheet.cell {
            if depth == cell.depth {
                let measured = cell.measuring.then(|| {
                    cell.text
                        .saturating_mul(sheet.row_repeat)
                        .saturating_mul(cell.columns)
                });
                sheet.column = cell.start.saturating_add(cell.columns);
                sheet.cell = None;
                if let Some(length) = measured {
                    self.add_total(length)?;
                }
            } else if name == b"office:annotation" && cell.measuring {
                cell.annotation_depth = cell.annotation_depth.saturating_sub(1);
            }
        } else if name == b"table:table-row" && sheet.row_depth == Some(depth) {
            sheet.row_depth = None;
            sheet.row_position = sheet.row_start.saturating_add(sheet.row_repeat);
        } else if name == b"table:table" && depth == sheet.table_depth {
            self.finish_sheet();
        }
        Ok(())
    }

    /// Store the record of the completed sheet and add its rectangle to the total.
    fn finish_sheet(&mut self) {
        let sheet = self.sheet.take().expect("an open sheet ends");
        // The limits of `occupy` bound the rectangle and the sum, so this addition cannot overflow.
        self.completed_cells += sheet.rows * sheet.columns;
        if let Some(runs) = sheet.runs {
            self.fill_runs = Some((runs, (sheet.rows, sheet.columns)));
        }
        self.sheets.push(ScannedSheet {
            name: sheet.name,
            rows: sheet.rows,
            columns: sheet.columns,
            errors: sheet.errors,
        });
    }
}

/// Extend the sheet extent by one occupied cell element, and check the grid rule, then the limits.
///
/// Inputs: the open sheet, the zero-based first column and the column repeat of the cell, the rectangle sum of
/// the completed sheets, and the limits.
/// Errors: the grid message for a position at row 1,048,576 or column 16,384 or later; then
/// `worksheet dimensions exceed workbook limits` for `max_rows` or `max_columns`; then
/// `workbook sheets exceed max_cells together` for the sum of the sheet rectangles.
fn occupy(
    sheet: &mut SheetScan,
    column: usize,
    columns: usize,
    completed_cells: usize,
    limits: &WorkbookLimits,
) -> Result<()> {
    // Both counts are at least 1, so the subtraction cannot underflow; a saturated sum fails the grid rule.
    let last_row = sheet.row_start.saturating_add(sheet.row_repeat) - 1;
    let last_column = column.saturating_add(columns) - 1;
    if last_row >= GRID_ROWS || last_column >= GRID_COLUMNS {
        return Err(invalid(format!(
            "the .ods sheet '{}' has a value beyond row 1,048,576 or column 16,384",
            sheet.name
        )));
    }
    let rows = sheet.rows.max(last_row + 1);
    let width = sheet.columns.max(last_column + 1);
    if (rows, width) == (sheet.rows, sheet.columns) {
        return Ok(());
    }
    sheet.rows = rows;
    sheet.columns = width;
    if rows > limits.max_rows || width > limits.max_columns {
        return Err(invalid("worksheet dimensions exceed workbook limits"));
    }
    if rows
        .checked_mul(width)
        .and_then(|cells| cells.checked_add(completed_cells))
        .is_none_or(|cells| cells > limits.max_cells)
    {
        return Err(invalid("workbook sheets exceed max_cells together"));
    }
    Ok(())
}

/// Parse checked bytes and decode the selected sheets in document order.
///
/// Inputs: the bytes and the scan of `read_checked`, the limits, and `selected(index, name)`, which chooses the
/// sheets to decode by zero-based document position and name. Output: the decoded sheets.
/// Errors: `Io("parse ODS workbook: ...")` when calamine rejects the file, for example white space between the
/// cells of a row; `the .ods workbook cannot be parsed: its sheets differ from the preflight` when its sheet names
/// differ from the scan; `Io("read ODS sheet: ...")`; and the decoded-size limits of the XLSX decoder.
/// The parser builds every sheet, so a sheet that is not selected still costs its parse; the scan bounds it.
pub(crate) fn decode_sheets(
    bytes: &[u8],
    scan: &Scan,
    limits: &WorkbookLimits,
    mut selected: impl FnMut(usize, &str) -> bool,
) -> Result<Vec<Sheet>> {
    let mut workbook: Ods<Cursor<&[u8]>> =
        Ods::new(Cursor::new(bytes)).map_err(|e| io_error("parse ODS workbook", e))?;
    let names = workbook.sheet_names();
    if names.len() != scan.sheets.len()
        || names
            .iter()
            .zip(&scan.sheets)
            .any(|(name, sheet)| *name != sheet.name)
    {
        return Err(invalid(
            "the .ods workbook cannot be parsed: its sheets differ from the preflight",
        ));
    }
    let mut totals = DecodedTotals::default();
    let mut sheets = Vec::new();
    for (index, scanned) in scan.sheets.iter().enumerate() {
        if !selected(index, &scanned.name) {
            continue;
        }
        let range = workbook
            .worksheet_range(&scanned.name)
            .map_err(|e| io_error("read ODS sheet", e))?;
        sheets.push(decode_sheet(&range, scanned, limits, &mut totals)?);
    }
    Ok(sheets)
}

/// Convert one parser value into a cell value.
///
/// Output: `Number`, `Bool`, `DateTime` (the ISO text), `Text` with the marker rule, or `Empty` for a blank cell
/// and an empty text, because DesignOptPy cannot tell the two apart and both languages must read the same table.
/// Errors: the text and marker errors of `decode_text`.
fn cell_value(cell: &Data, limits: &WorkbookLimits) -> Result<CellValue> {
    Ok(match cell {
        Data::Empty => CellValue::Empty,
        Data::String(text) if text.is_empty() => CellValue::Empty,
        Data::String(text) => decode_text(text.clone(), limits)?,
        Data::Float(value) => CellValue::Number(*value),
        Data::Int(value) => CellValue::Number(*value as f64),
        Data::Bool(value) => CellValue::Bool(*value),
        Data::DateTime(value) => CellValue::DateTime(value.to_string()),
        Data::DateTimeIso(value) | Data::DurationIso(value) => CellValue::DateTime(value.clone()),
        Data::Error(value) => CellValue::Error(value.to_string()),
    })
}

/// Return the text of an error cell, as DesignOptPy writes the parser value with Python `str`.
///
/// Input: the parser value at an error position. Output: a text as it is, also empty text; a number as
/// `python_float_text` writes it, such as `1.0`; a Boolean as `True` or `False`; a date or time value as
/// `python_date_time_text` writes it, such as `2024-01-02 03:04:05` for `2024-01-02T03:04:05`.
fn error_text(cell: &Data) -> String {
    match cell {
        Data::Float(value) => python_float_text(*value),
        Data::Bool(true) => "True".to_owned(),
        Data::Bool(false) => "False".to_owned(),
        Data::DateTimeIso(text) => python_date_time_text(text, false),
        Data::DurationIso(text) => python_date_time_text(text, true),
        other => other.to_string(),
    }
}

/// A time of day as Python stores it: hour 0 to 23, minute and second 0 to 59, and microseconds.
struct Clock {
    /// Hour, 0 to 23.
    hour: u32,
    /// Minute, 0 to 59.
    minute: u32,
    /// Second, 0 to 59. A leap second 60 becomes 59, because Python times have no leap second.
    second: u32,
    /// Microseconds, 0 to 999,999: the fraction of the second, truncated.
    microsecond: u32,
}

impl Clock {
    /// Return the Python `str` text of the time: `HH:MM:SS`, plus `.ffffff` when the microseconds are not 0.
    fn text(&self) -> String {
        let mut text = format!("{:02}:{:02}:{:02}", self.hour, self.minute, self.second);
        if self.microsecond != 0 {
            text.push_str(&format!(".{:06}", self.microsecond));
        }
        text
    }
}

/// A reader of the fields of one date or time text, with the rules of the chrono 0.4 parser.
///
/// A number may follow white space and has 1 to a fixed count of ASCII digits. A separator matches exactly.
/// `space` skips white space where the chrono formats allow it.
struct Fields<'t> {
    /// The text after the position.
    rest: &'t str,
}

impl<'t> Fields<'t> {
    /// Skip any white space.
    fn space(&mut self) {
        self.rest = self.rest.trim_start();
    }

    /// Consume `separator` exactly, or return `None`.
    fn separator(&mut self, separator: &str) -> Option<()> {
        self.rest = self.rest.strip_prefix(separator)?;
        Some(())
    }

    /// Consume up to `width` ASCII digits, at least one, and return their value.
    fn digits(&mut self, width: usize) -> Option<i64> {
        let length = self
            .rest
            .bytes()
            .take(width)
            .take_while(u8::is_ascii_digit)
            .count();
        if length == 0 {
            return None;
        }
        let (digits, rest) = self.rest.split_at(length);
        self.rest = rest;
        digits.bytes().try_fold(0i64, |value, digit| {
            value.checked_mul(10)?.checked_add(i64::from(digit - b'0'))
        })
    }

    /// Read a number of 1 to `width` digits after optional white space, inside `range`.
    fn number(&mut self, width: usize, range: std::ops::RangeInclusive<u32>) -> Option<u32> {
        self.space();
        self.digits(width)
            .and_then(|value| u32::try_from(value).ok())
            .filter(|value| range.contains(value))
    }

    /// Read a year after optional white space: 1 to 4 digits, or a sign and any count of digits.
    fn year(&mut self) -> Option<i64> {
        self.space();
        if let Some(rest) = self.rest.strip_prefix('-') {
            self.rest = rest;
            self.digits(usize::MAX).map(|value| -value)
        } else if let Some(rest) = self.rest.strip_prefix('+') {
            self.rest = rest;
            self.digits(usize::MAX)
        } else {
            self.digits(4)
        }
    }

    /// Read an optional fraction of a second, `.` and at least one digit, as nanoseconds. Digits after the ninth
    /// are skipped. Without `.`, the fraction is 0.
    fn nanoseconds(&mut self) -> Option<u32> {
        let Some(rest) = self.rest.strip_prefix('.') else {
            return Some(0);
        };
        self.rest = rest;
        let start = self.rest.len();
        let value = self.digits(9)?;
        let scale = 10i64.pow(u32::try_from(9 - (start - self.rest.len())).ok()?);
        self.rest = self
            .rest
            .trim_start_matches(|digit: char| digit.is_ascii_digit());
        u32::try_from(value * scale).ok()
    }

    /// Read `second[.fraction]` and return the clock of `hour:minute:second`. A leap second 60 keeps second 59.
    fn clock(&mut self, hour: u32, minute: u32) -> Option<Clock> {
        let second = self.number(2, 0..=60)?;
        let nanosecond = self.nanoseconds()?;
        Some(Clock {
            hour,
            minute,
            second: second.min(59),
            microsecond: nanosecond / 1_000,
        })
    }

    /// Read `year-month-day` and return the date text of Python, `YYYY-MM-DD`, for a valid date of the years 1
    /// to 9999.
    fn date(&mut self) -> Option<String> {
        let year = self.year()?;
        self.space();
        self.separator("-")?;
        let month = self.number(2, 1..=12)?;
        self.space();
        self.separator("-")?;
        let day = self.number(2, 1..=31)?;
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        let days = match month {
            2 if leap => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        ((1..=9999).contains(&year) && day <= days)
            .then(|| format!("{year:04}-{month:02}-{day:02}"))
    }

    /// Read a whole duration text, `PT<hour>H<minute>M<second>[.<fraction>]S`, without white space at the end.
    fn duration(&mut self) -> Option<Clock> {
        self.separator("PT")?;
        let hour = self.number(2, 0..=23)?;
        self.separator("H")?;
        let minute = self.number(2, 0..=59)?;
        self.separator("M")?;
        let clock = self.clock(hour, minute)?;
        self.separator("S")?;
        self.rest.is_empty().then_some(clock)
    }

    /// Read a whole date and time text, `year-month-dayThour:minute:second[.fraction]`, and return the Python
    /// text `YYYY-MM-DD HH:MM:SS[.ffffff]`.
    fn date_and_time(&mut self) -> Option<String> {
        let date = self.date()?;
        self.space();
        self.separator("T")?;
        let hour = self.number(2, 0..=23)?;
        self.space();
        self.separator(":")?;
        let minute = self.number(2, 0..=59)?;
        self.space();
        self.separator(":")?;
        let clock = self.clock(hour, minute)?;
        self.end(format!("{date} {}", clock.text()))
    }

    /// Read a whole time text, `hour:minute[:second[.fraction]]`. Without the seconds, the time ends after the
    /// minute with second 0.
    fn time_of_day(&mut self) -> Option<Clock> {
        let hour = self.number(2, 0..=23)?;
        self.space();
        self.separator(":")?;
        let minute = self.number(2, 0..=59)?;
        let after_minute = self.rest;
        self.space();
        let seconds = self.separator(":").and_then(|()| self.clock(hour, minute));
        let clock = seconds.unwrap_or_else(|| {
            self.rest = after_minute;
            Clock {
                hour,
                minute,
                second: 0,
                microsecond: 0,
            }
        });
        self.end(clock)
    }

    /// Skip trailing white space and return `value` when no text remains.
    fn end<T>(&mut self, value: T) -> Option<T> {
        self.space();
        self.rest.is_empty().then_some(value)
    }
}

/// Return the text that DesignOptPy writes with Python `str` for the parser value of a date or time cell.
///
/// Inputs: the ISO text of the cell, and whether it comes from `office:time-value` (a duration) instead of
/// `office:date-value`. Output:
/// - A duration `PT<hour>H<minute>M<second>[.<fraction>]S`, with an hour of 0 to 23, gives the time, such as
///   `03:04:05` for `PT03H04M05S`.
/// - A date value with `T` gives the date and the time, such as `2024-01-02 03:04:05` for `2024-01-02T03:04:05`.
/// - A date value with `:` and without `T` gives the time, with optional seconds, such as `03:04:00` for `03:04`.
/// - Another date value gives the date, such as `2024-01-02`.
/// - A fraction of a second adds six digits of microseconds, truncated, such as `03:04:05.500000`, unless they
///   are all 0. A leap second 60 gives second 59.
/// - Every field may follow white space, and the text may end with white space. A year has 1 to 4 digits, or a
///   sign and more. A text that does not parse, a day that its month does not have, and a date outside the years
///   1 to 9999 stay as they are.
///
/// Theory: python-calamine 0.9.1 converts these values to Python `date`, `datetime`, and `time` objects with the
/// chrono 0.4 parser (`NaiveDateTime`, `NaiveTime`, and `NaiveDate` from text, and the duration format
/// `PT%HH%MM%S%.fS`). It keeps the text when a conversion fails or the year is outside the Python range.
/// DesignOptPy then writes the error text with `str`. These rules repeat that path without the chrono dependency.
fn python_date_time_text(text: &str, duration: bool) -> String {
    let mut fields = Fields { rest: text };
    let converted = if duration {
        fields.duration().map(|clock| clock.text())
    } else if text.contains('T') {
        fields.date_and_time()
    } else if text.contains(':') {
        fields.time_of_day().map(|clock| clock.text())
    } else {
        fields.date().and_then(|date| fields.end(date))
    };
    converted.unwrap_or_else(|| text.to_owned())
}

/// Return the text that Python `str` gives for a float.
///
/// Input: any `f64`. Output: `nan`, `inf`, or `-inf` for a nonfinite value. A finite value gets the shortest
/// decimal digits that read back as the same value. Zero and a magnitude of at least 1e-4 and below 1e16 are
/// written as a fixed-point number with at least one decimal, such as `1.0`, `-0.0`, or `0.0001`. Other magnitudes
/// use an exponent with a sign and at least two digits, such as `1e+16` or `1.5e-07`.
///
/// Theory: the Rust `Debug` text of `f64` has the same shortest digits, the same nonfinite texts except `NaN`, and
/// the same switch to the exponent form. Only its exponent differs, such as `1e16` and `1.5e-7`, so the function
/// rewrites the exponent.
fn python_float_text(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    let text = format!("{value:?}");
    match text.split_once('e') {
        Some((mantissa, exponent)) => {
            let (sign, digits) = exponent
                .strip_prefix('-')
                .map_or(('+', exponent), |digits| ('-', digits));
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        None => text,
    }
}

/// Decode one parsed sheet into a dense grid from cell A1, and mark its error cells.
///
/// Inputs: the parser range, the scan record of the sheet, the limits, and the running totals of the read.
/// Output: the sheet. An error position gets `Error` with the parser text of the position, also empty text; an
/// error position of a decoded row beyond the parser grid pads the row and gets `Error("")`.
/// Errors: the decoded-size limits shared with the XLSX decoder, and the errors of `cell_value`.
fn decode_sheet(
    range: &calamine::Range<Data>,
    scanned: &ScannedSheet,
    limits: &WorkbookLimits,
    totals: &mut DecodedTotals,
) -> Result<Sheet> {
    let mut rows = Vec::new();
    if let Some((last_row, last_col)) = range.end() {
        let height = last_row as usize + 1;
        let width = last_col as usize + 1;
        add_decoded_grid(totals, height, width, limits)?;
        rows = vec![vec![CellValue::Empty; width]; height];
        let (start_row, start_col) = range.start().unwrap_or((0, 0));
        for (row, col, cell) in range.cells() {
            let text_len = match cell {
                Data::String(value) | Data::DateTimeIso(value) | Data::DurationIso(value) => {
                    value.len()
                }
                _ => 0,
            };
            add_decoded_text(totals, text_len, limits)?;
            let position = (start_row as usize + row, start_col as usize + col);
            rows[position.0][position.1] = if scanned.errors.contains(&position) {
                CellValue::Error(error_text(cell))
            } else {
                cell_value(cell, limits)?
            };
        }
    }
    for &(row, column) in &scanned.errors {
        if let Some(cells) = rows.get_mut(row) {
            if column >= cells.len() {
                cells.resize(column + 1, CellValue::Empty);
            }
            if !matches!(cells[column], CellValue::Error(_)) {
                cells[column] = CellValue::Error(String::new());
            }
        }
    }
    Ok(Sheet {
        name: scanned.name.clone(),
        rows,
    })
}

#[cfg(test)]
#[path = "../tests/private/opendocument_scan_follows_the_python_reference_vector.rs"]
mod opendocument_scan_follows_the_python_reference_vector;
