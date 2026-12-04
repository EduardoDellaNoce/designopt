//! Run typed comparison cases with common random numbers and summarize measured results.
//!
//! Each case receives a fresh clone of one caller-supplied random-generator state.
//! Matched starts control initial sampling variation. Different algorithms can consume later draws differently.
//! Missing retained evidence stays unavailable. It is never replaced by a fabricated zero.
//!
//! The streaming runners (`iter_batch`, `iter_batch_box`, `iter_batch_components`) run the cases one after
//! another on the calling thread. The collecting runners (`run_batch_parallel`, `run_batch_box_parallel`,
//! `run_batch_components_parallel`) can run the cases on several threads. The cases are independent:
//! each one starts from its own generator clone and its own evaluator, and no case reads the output of another.
//! So the thread schedule changes no value, label, status, or counter.
//! Host callbacks run on their owner thread only, so the Python and bridge batch functions use the streams.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::components::{
    ComponentCountSchedule, ComponentLayout, ComponentOptimizationResult, ComponentSsoOptions,
    ComponentTerminationReason, optimize_components,
};
use crate::{
    BoxOptimizationResult, BoxSsoOptions, GrowthAdaptation, OptimizationPhase,
    SsoTerminationReason, optimize_box,
};
use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignBox, DesignEvaluator, DesignOptError, Result};
use designopt_io::csv::{CsvOptions, read_csv, write_csv};
use designopt_io::literals::{LiteralLimits, SpreadsheetValue, parse_spreadsheet_value};
use designopt_io::workbook::{
    CellValue, Sheet, SheetSelection, WorkbookData, WorkbookLimits, read_workbook_sheet, write_xlsx,
};
use designopt_regions::{
    BoundingBoxRegion, ConvexHullRegion, CornerRemovalRegion, GeometryStatus, MeasureEstimate,
    PlanarRegion, Region,
};
use ndarray::Array1;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

mod limits;
pub use limits::*;
// Figure-free comparison data: metric series, box measure normalization, and sensitivity selections.
mod comparison;
pub use comparison::*;

/// One named comparison case with fully typed options.
/// A reference identifier links the case to another case in the same batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchCase<O> {
    /// Unique nonblank case identifier.
    pub id: String,
    /// Optional identifier of a comparison reference in this batch.
    pub reference_id: Option<String>,
    /// Effective case options. Resolve defaults before constructing the case.
    pub options: O,
}

impl<O> BatchCase<O> {
    /// Construct a case with a nonblank identifier and typed effective options.
    /// Batch construction later checks uniqueness and reference targets across all cases.
    pub fn new(id: impl Into<String>, reference_id: Option<String>, options: O) -> Result<Self> {
        let id = id.into();
        if id.trim().is_empty()
            || reference_id
                .as_ref()
                .is_some_and(|value| value.trim().is_empty())
        {
            return Err(DesignOptError::InvalidInput(
                "batch identifiers must be nonblank".into(),
            ));
        }
        Ok(Self {
            id,
            reference_id,
            options,
        })
    }
}

/// One literal batch option. Blank values inherit the fixed option instead of replacing it.
/// Arrays retain row structure. Text remains data and is never evaluated as executable code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BatchOptionValue {
    /// Blank cell or whitespace-only text.
    Blank,
    /// Logical true or false.
    Boolean(bool),
    /// A real scalar, including explicit NaN or signed infinity for downstream validation.
    Number(f64),
    /// Literal text, including configured policy names.
    Text(String),
    /// Numeric vector or matrix, with row and column shape retained.
    Matrix(ndarray::Array2<f64>),
    /// Rectangular rows of heterogeneous or nested literal values.
    Cells(Vec<Vec<BatchOptionValue>>),
}

/// Literal option values keyed by batch-table column.
///
/// # Columns
///
/// This section is the column contract of box and component batch tables. `read_batch_cases` reads the
/// literal cells. `prepare_box_batch_cases` and `prepare_component_batch_cases` apply each row over fixed
/// options. Each column name other than `id` and `reference_id` is an option name of DesignOptPy,
/// compared exactly: case-sensitive, untrimmed, with no spelling variants. Every name is checked before any value, also in an all-blank column. A column that the workflow does
/// not implement fails, and so does a column of the other workflow. Column order has no effect.
///
/// Both workflows accept `requirement_space`, `apply_leanness`, `number_samples`, `exploration_samples`,
/// `consolidation_samples`, `growth_rate`, `adaptive_growth`, `do_not_adapt_on_full_purity`,
/// `minimum_growth_rate`, `maximum_growth_rate`, `minimum_purity_for_adaptation`, `maximum_purity_for_adaptation`,
/// `minimum_growth_factor`, `maximum_growth_factor`, `growth_adaptation`, `growth_adaptation_options`,
/// `target_accepted_fraction`, `minimum_purity_reset`, `exploration_geometry_tolerance`, `exploration_purity`,
/// `consolidation_purity`, `maximum_iterations`, `maximum_exploration_iterations`, `maximum_consolidation_iterations`,
/// `maximum_function_evaluations`, `maximum_exploration_evaluations`, `maximum_consolidation_evaluations`,
/// `fixed_exploration_iterations`, `fixed_consolidation_iterations`, `trimming_passes`, `maximum_trimming_passes`,
/// `trimming_order`, `leanness_order`, `save_geometry_change`, `save_evaluated_samples`, `save_evaluation`,
/// `save_design_score`, `save_is_good_performance`, `save_is_physically_feasible`, `save_is_acceptable`,
/// `save_is_useful`, and `save_evaluation_metadata`.
/// Box tables also accept `trimming_slack` (real, in `[0, 1]`), `save_candidate_box_before_trim`, and
/// `save_candidate_box_after_trim`. Component tables also accept `minimum_padding`, `maximum_padding`, `use_padding`,
/// `use_shape_samples_exploration`, `use_shape_samples_consolidation`, `shape_type`, `shape_type_exploration`,
/// `shape_type_consolidation`, `shape_samples_useful_exploration`, `shape_samples_useful_consolidation`,
/// `reuse_previous_samples`, `maximum_sampler_evaluations`, `candidate_sampler_options`, `save_trimming_diagnostics`,
/// `defer_leanness_updates`, `save_padding_samples`, `save_candidate_regions_before_trim`,
/// `save_candidate_regions_after_trim`, `save_sampling_box_before_trim`, and `save_sampling_box_after_trim`.
///
/// Value rules:
/// - A blank cell inherits the fixed option. Numeric zero is an explicit value. A quoted empty string is text.
/// - `[]` sets an optional field to `None` and fails on a field without `None`. `growth_adaptation` `[]` selects `volume`.
/// - `Inf` means no limit only on the three evaluation caps, `maximum_trimming_passes`, `maximum_sampler_evaluations`,
///   and the key `maximum_refill_batch_size`. Any other `Inf`, and every `-Inf` or `NaN`, fails.
/// - Enumerated text compares exactly. `requirement_space` is `Omega0` to `Omega3`. `apply_leanness` is `always`,
///   `end-only`, or `never`. `trimming_passes` is `single`, `reduced`, or `full`. `trimming_order` is `score-ascending`,
///   `score-descending`, `score-ascending-then-descending`, or `random`. `leanness_order` takes one order, so the
///   combined order fails. `growth_adaptation` is `linear`, `volume`, or `volume-conservative`. `shape_type*` is
///   `advanced` or `simple`.
/// - `number_samples` is a whole number of at least 1, or a schedule vector with one row or one column (`[2 4]`,
///   `[2;4]`, `{2,4}`) whose last entry repeats. `[]` fails. `prepare_box_options` and
///   `prepare_component_batch_cases` state how a vector fills the phase schedules.
/// - Name-value cells have the form of `name_value_configuration`.
///   `growth_adaptation_options` takes only `minimum_growth_exponent` (finite, positive) and fails with `linear`.
///   `candidate_sampler_options` takes only `maximum_batches` (whole, at least 1, default 1000; `Inf` and `[]` fail,
///   because a rejection sampler without a batch cap need not end on an empty region) and
///   `maximum_refill_batch_size` (whole, at least 1, or `Inf` or `[]` for no cap).
/// - `minimum_padding` and `maximum_padding` set the padding schedules (scalar or vector). `[]` means no limit.
///   `maximum_sampler_evaluations` is a positive integer, `Inf`, or `[]`.
/// - Each `save_*` column is one Boolean: `true` or `false` in any letter case, or a Boolean cell. Some Rust
///   fields hold several columns: box `save_labels` holds the five label columns, component `retain_evaluations`
///   holds them and `save_evaluation`, and component `retain_regions` holds the two region columns. Such a field is
///   true when a nonblank member is true, false when every nonblank member is false, and inherited when all are blank.
///   `save_sampling_box_*` names arrays that Rust results do not hold, so only false or blank is accepted.
/// - Shape columns, per phase: `use_shape_samples_<phase>` true turns the rows on, false turns them off, and blank
///   keeps the fixed state. While the rows are on, the type is `shape_type`, else `shape_type_<phase>`, else the
///   fixed type, else the phase default (`advanced` in exploration, `simple` in consolidation). A removed phase
///   holds no type, so turning it on without a type column gives the phase default.
/// - Columns that hold functions, their `<function>_options` cells, and `logging_level` fail. Text never names
///   executable code, and a native run writes progress records through the `log` facade.
///   `prepare_batch_cases` with a caller-owned `apply` callback resolves such values for other option types.
pub type BatchConfiguration = BTreeMap<String, BatchOptionValue>;

/// Native table resource bounds, the text delimiter, and workbook selection. Limits include the header row.
#[derive(Debug, Clone)]
pub struct BatchTableOptions {
    /// Delimited-text byte, row, column, and decoded field bounds. Its `delimiter` and `rectangular` fields are
    /// not used: the delimiter comes from `delimiter`, and rows are always rectangular. `validate` rejects a
    /// `csv.delimiter` other than the default comma, so that a delimiter set there is never ignored silently.
    pub csv: CsvOptions,
    /// Delimiter of a delimited-text table: one ASCII byte other than a double quote, a carriage return, a line
    /// feed, or NUL. `None` (the default) selects by suffix: comma for `.csv`, tab for `.tsv`, and detection from
    /// the header line for `.txt` and `.dat` (see `read_batch_cases`). `Some` replaces the suffix rule for every
    /// delimited-text suffix. A workbook path with `Some` is an input error, and `write_batch_cases` rejects
    /// `Some`. DesignOptPy has the same option as the `delimiter` keyword of `read_batch_cases`.
    pub delimiter: Option<u8>,
    /// XLSX and ODS archive, expanded worksheet, cell, and text bounds.
    pub workbook: WorkbookLimits,
    /// Select an exact workbook sheet name. `None` uses the first sheet in workbook (XLSX) or document (ODS) order.
    pub sheet: Option<String>,
    /// Shared native literal byte, nesting-depth, and scalar-element limits.
    pub literals: LiteralLimits,
}

impl Default for BatchTableOptions {
    /// Use native IO table limits, the suffix delimiter rule, the first sheet, 32 literal levels, and 100000 scalar
    /// elements per cell.
    fn default() -> Self {
        Self {
            csv: CsvOptions::default(),
            delimiter: None,
            workbook: WorkbookLimits::default(),
            sheet: None,
            literals: LiteralLimits::default(),
        }
    }
}

impl BatchTableOptions {
    /// Validate native table and literal bounds and the delimiter before reading or formatting any cells.
    ///
    /// Errors: the bound errors of `CsvOptions`, `WorkbookLimits`, and `LiteralLimits`;
    /// `delimiter must be one ASCII character other than a double quote, a line break, or NUL` for an invalid
    /// `delimiter` (the message of DesignOptPy); and an error for a `csv.delimiter` other than the comma.
    pub fn validate(&self) -> Result<()> {
        self.csv.validate()?;
        if self
            .delimiter
            .is_some_and(|byte| !byte.is_ascii() || matches!(byte, 0 | b'"' | b'\r' | b'\n'))
        {
            return Err(DesignOptError::InvalidInput(
                "delimiter must be one ASCII character other than a double quote, a line break, or NUL"
                    .into(),
            ));
        }
        if self.csv.delimiter != b',' {
            return Err(DesignOptError::InvalidInput(
                "batch tables take their delimiter from BatchTableOptions::delimiter; \
                 leave csv.delimiter at its default comma"
                    .into(),
            ));
        }
        self.workbook.validate()?;
        let _ = parse_spreadsheet_value("", &self.literals)?;
        Ok(())
    }
}

/// The delimiter candidates of the header detection, in tie order: tab, semicolon, comma, and vertical bar.
/// A space is never a delimiter.
const DELIMITER_CANDIDATES: [u8; 4] = *b"\t;,|";

/// Return the delimiter of a `.txt` or `.dat` batch table from its header line.
///
/// Input: the bounded file bytes. A leading UTF-8 byte order mark is skipped. The header line is the bytes before
/// the first carriage return or line feed. Output: the candidate (tab, semicolon, comma, or vertical bar) that
/// occurs most often outside double-quoted text; a tie selects the earlier candidate in that order. A double quote
/// toggles the quoted state, so a doubled quote inside quoted text changes nothing.
/// Errors: `InvalidInput` with the detection message of DesignOptPy when no candidate occurs.
///
/// Theory: the header holds names only, so a comma or a semicolon inside a matrix literal of a data row cannot
/// affect the choice. Every valid table has the two headers `id` and `reference_id`, so its header holds at least
/// one delimiter. DesignOptPy counts decoded characters; the counts are equal, because every candidate and the
/// double quote are ASCII and no byte of a multi-byte UTF-8 sequence is ASCII.
fn detect_delimiter(bytes: &[u8]) -> Result<u8> {
    let text = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    let header = text
        .split(|byte| matches!(byte, b'\r' | b'\n'))
        .next()
        .unwrap_or_default();
    let mut counts = [0usize; DELIMITER_CANDIDATES.len()];
    let mut quoted = false;
    for &byte in header {
        if byte == b'"' {
            quoted = !quoted;
        } else if !quoted
            && let Some(index) = DELIMITER_CANDIDATES
                .iter()
                .position(|&candidate| candidate == byte)
        {
            counts[index] += 1;
        }
    }
    // A strictly larger count replaces the choice, so the first of equal counts wins.
    let mut best = 0;
    for index in 1..counts.len() {
        if counts[index] > counts[best] {
            best = index;
        }
    }
    if counts[best] == 0 {
        return Err(DesignOptError::InvalidInput(
            "cannot detect the delimiter of the batch table header; separate the header names with a tab, \
             semicolon, comma, or vertical bar, or pass delimiter"
                .into(),
        ));
    }
    Ok(DELIMITER_CANDIDATES[best])
}

/// Parse one bounded spreadsheet literal without executing an expression.
/// Accept Booleans, real scalars, quoted text, `[1 2; 3 4]` numeric matrices, and `{...}` cell arrays.
/// Commas separate vector or cell elements. Plain unrecognized text remains literal text. Blank means inheritance.
/// Text bytes, nesting depth, and total scalar elements obey `options`.
pub fn parse_batch_option(text: &str, options: &BatchTableOptions) -> Result<BatchOptionValue> {
    options.validate()?;
    if text.trim().is_empty() {
        return Ok(BatchOptionValue::Blank);
    }
    parse_spreadsheet_value(text, &options.literals).map(batch_literal_value)
}

/// Preserve the shared parser's matrix/cell structure. Only a raw blank table cell means inheritance.
fn batch_literal_value(value: SpreadsheetValue) -> BatchOptionValue {
    match value {
        SpreadsheetValue::Number(value) => BatchOptionValue::Number(value),
        SpreadsheetValue::Bool(value) => BatchOptionValue::Boolean(value),
        SpreadsheetValue::Text(value) => BatchOptionValue::Text(value),
        SpreadsheetValue::Matrix(value) => BatchOptionValue::Matrix(value),
        SpreadsheetValue::Cells(rows) => BatchOptionValue::Cells(
            rows.into_iter()
                .map(|row| row.into_iter().map(batch_literal_value).collect())
                .collect(),
        ),
    }
}

/// Read literal batch configurations from a native delimited-text or workbook table.
///
/// The file suffix, compared without ASCII letter case, selects the reader:
///
/// | Suffix | Reader | Delimiter when `options.delimiter` is `None` |
/// | --- | --- | --- |
/// | `.csv` | delimited text | comma |
/// | `.tsv` | delimited text | tab |
/// | `.txt`, `.dat` | delimited text | detected from the header line |
/// | `.xlsx`, `.xlsm`, `.xltx`, `.xltm` | Office Open XML workbook, `options.sheet` or the first sheet | not applicable |
/// | `.ods` | OpenDocument workbook, `options.sheet` or the first sheet in document order | not applicable |
///
/// `.xltx` and `.xltm` are Excel templates in the archive format of `.xlsx` and `.xlsm`. Reading `.xlsm` and
/// `.xltm` runs no macros. An explicit `options.delimiter` replaces the suffix rule for every delimited-text
/// suffix. Detection (`.txt` and `.dat`): skip a UTF-8 byte order mark, take the bytes before the first carriage
/// return or line feed, and count tab, semicolon, comma, and vertical bar outside double-quoted text; the largest
/// count wins, and a tie selects the earlier one in that order. A space is never a delimiter, because a matrix
/// literal such as `[1 2]` holds spaces. The rule reads only the header, which holds names, so a comma inside a
/// matrix literal of a data row cannot change the choice. Delimited text then follows the CSV rules: a double quote
/// quotes a field, a doubled quote is one quote, rows are rectangular, and `options.csv` bounds the bytes, rows,
/// columns, and fields.
///
/// Require unique exact `id` and `reference_id` headers. Trim identifiers and retain source-row order.
/// A blank or repeated `id` fails. A nonblank `reference_id` must name an `id` of the same table.
/// Workbook selection is explicit or uses the first sheet. Only the selected sheet is decoded; the file-level
/// workbook preflight still checks every entry or sheet. Readers never evaluate formulas or launch external programs.
///
/// Errors (`InvalidInput`, with the messages of DesignOptPy for the first three): an unsupported suffix, such as a
/// legacy `.xls` or binary `.xlsb` workbook, gives `batch tables must be delimited text (.csv, .tsv, .txt, .dat)
/// or workbooks (.xlsx, .xlsm, .xltx, .xltm, .ods); save a .xls or .xlsb workbook as .xlsx`, also with a
/// delimiter; a workbook suffix with `Some` delimiter gives `delimiter applies only to delimited text tables
/// (.csv, .tsv, .txt, .dat)`; a header without a candidate gives the detection error; and the option, limit,
/// header, identifier, and cell errors of the table rules. A file that cannot be opened or read is `Io`.
pub fn read_batch_cases(
    path: impl AsRef<Path>,
    options: &BatchTableOptions,
) -> Result<Vec<BatchCase<BatchConfiguration>>> {
    options.validate()?;
    let path = path.as_ref();
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let rows = match extension.as_str() {
        "csv" | "tsv" | "txt" | "dat" => {
            let bytes = read_text_table(path, options.csv.max_bytes)?;
            let delimiter = match (options.delimiter, extension.as_str()) {
                (Some(delimiter), _) => delimiter,
                (None, "csv") => b',',
                (None, "tsv") => b'\t',
                (None, _) => detect_delimiter(&bytes)?,
            };
            let csv = CsvOptions {
                delimiter,
                rectangular: true,
                ..options.csv.clone()
            };
            read_csv(bytes.as_slice(), &csv)?
                .into_iter()
                .map(|row| row.into_iter().map(CellValue::Text).collect())
                .collect::<Vec<Vec<CellValue>>>()
        }
        "xlsx" | "xlsm" | "xltx" | "xltm" | "ods" => {
            if options.delimiter.is_some() {
                return Err(DesignOptError::InvalidInput(
                    "delimiter applies only to delimited text tables (.csv, .tsv, .txt, .dat)"
                        .into(),
                ));
            }
            // Decode only the selected sheet. The file-level preflight still checks the whole workbook.
            let selection = match &options.sheet {
                Some(name) => SheetSelection::Named(name),
                None => SheetSelection::First,
            };
            read_workbook_sheet(path, &options.workbook, selection)?
                .ok_or_else(|| {
                    DesignOptError::InvalidInput("batch workbook has no selected sheet".into())
                })?
                .rows
        }
        _ => {
            return Err(DesignOptError::InvalidInput(
                "batch tables must be delimited text (.csv, .tsv, .txt, .dat) or workbooks \
                 (.xlsx, .xlsm, .xltx, .xltm, .ods); save a .xls or .xlsb workbook as .xlsx"
                    .into(),
            ));
        }
    };
    batch_cases_from_rows(&rows, options)
}

/// Read the bytes of a delimited-text batch table once, bounded by `max_bytes`.
///
/// Inputs: the file path and the byte limit of `BatchTableOptions::csv`. Output: the file bytes, which the
/// delimiter detection and the CSV parser both use. Errors: `Io` when the file cannot be opened or read, and
/// `InvalidInput("input exceeds its byte limit")`, the message of the native CSV reader, for a larger file.
fn read_text_table(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path)
        .map_err(|error| DesignOptError::Io(format!("open batch table: {error}")))?;
    let mut bytes = Vec::new();
    // `CsvOptions::validate` keeps `max_bytes` below `usize::MAX`, so the sentinel byte fits.
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| DesignOptError::Io(format!("read batch table: {error}")))?;
    if bytes.len() > max_bytes {
        return Err(DesignOptError::InvalidInput(
            "input exceeds its byte limit".into(),
        ));
    }
    Ok(bytes)
}

/// Convert a bounded literal cell grid into configurations. Missing workbook tail cells inherit fixed options.
fn batch_cases_from_rows(
    rows: &[Vec<CellValue>],
    options: &BatchTableOptions,
) -> Result<Vec<BatchCase<BatchConfiguration>>> {
    let first = rows.first().ok_or_else(|| {
        DesignOptError::InvalidInput("batch table requires id and reference_id headers".into())
    })?;
    let mut headers = first
        .iter()
        .map(|cell| match cell {
            CellValue::Text(text) => Ok(text.clone()),
            _ => Err(DesignOptError::InvalidInput(
                "batch headers must be text".into(),
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(first) = headers.first_mut() {
        *first = first.trim_start_matches('\u{feff}').to_owned();
    }
    if headers.iter().collect::<BTreeSet<_>>().len() != headers.len()
        || headers.iter().any(|name| name.trim().is_empty())
    {
        return Err(DesignOptError::InvalidInput(
            "batch headers must be unique and nonblank".into(),
        ));
    }
    let id_column = headers
        .iter()
        .position(|name| name == "id")
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "batch table requires exact id and reference_id columns".into(),
            )
        })?;
    let reference_column = headers
        .iter()
        .position(|name| name == "reference_id")
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "batch table requires exact id and reference_id columns".into(),
            )
        })?;
    let mut cases = Vec::new();
    for (index, row) in rows.iter().enumerate().skip(1) {
        if row.len() > headers.len() {
            return Err(DesignOptError::InvalidInput(format!(
                "batch row {} exceeds header width",
                index + 1
            )));
        }
        let identifier = |column: usize| -> Result<String> {
            Ok(match row.get(column).unwrap_or(&CellValue::Empty) {
                CellValue::Empty => String::new(),
                CellValue::Text(text) => text.trim().to_owned(),
                CellValue::Number(value) if value.is_finite() => value.to_string(),
                _ => {
                    return Err(DesignOptError::InvalidInput(format!(
                        "batch row {} has an invalid identifier",
                        index + 1
                    )));
                }
            })
        };
        let id = identifier(id_column)?;
        let reference = identifier(reference_column)?;
        let mut configuration = BTreeMap::new();
        for (column, header) in headers.iter().enumerate() {
            if column == id_column || column == reference_column {
                continue;
            }
            let value = match row.get(column).unwrap_or(&CellValue::Empty) {
                CellValue::Empty => BatchOptionValue::Blank,
                CellValue::Bool(value) => BatchOptionValue::Boolean(*value),
                CellValue::Number(value) => BatchOptionValue::Number(*value),
                CellValue::Text(text) => {
                    parse_batch_option(text, options).map_err(|error| annotate_case(error, &id))?
                }
                _ => {
                    return Err(DesignOptError::InvalidInput(format!(
                        "batch case '{id}' option '{header}' contains an error or date cell"
                    )));
                }
            };
            configuration.insert(header.clone(), value);
        }
        cases.push(BatchCase::new(
            id,
            (!reference.is_empty()).then_some(reference),
            configuration,
        )?);
    }
    validate_batch_cases(&cases, |_| Ok(()))?;
    Ok(cases)
}

/// Convert configurations into typed options, applying each nonblank case value over `fixed`.
/// `apply` mutates one canonical option. `validate` checks every completed record before any runner starts.
/// Callbacks can resolve caller-owned configured functions without evaluating function names from input data.
pub fn prepare_batch_cases<O: Clone>(
    cases: &[BatchCase<BatchConfiguration>],
    fixed: &O,
    mut apply: impl FnMut(&mut O, &str, &BatchOptionValue) -> Result<()>,
    mut validate: impl FnMut(&O) -> Result<()>,
) -> Result<Vec<BatchCase<O>>> {
    validate_batch_cases(cases, |_| Ok(()))?;
    let mut prepared = Vec::with_capacity(cases.len());
    for case in cases {
        let mut options = fixed.clone();
        for (name, value) in &case.options {
            if !matches!(value, BatchOptionValue::Blank) {
                apply(&mut options, name, value).map_err(|error| annotate_case(error, &case.id))?;
            }
        }
        validate(&options).map_err(|error| annotate_case(error, &case.id))?;
        prepared.push(BatchCase {
            id: case.id.clone(),
            reference_id: case.reference_id.clone(),
            options,
        });
    }
    Ok(prepared)
}

/// Convert a literal option into typed JSON data for the existing Serde option contracts.
/// Integral finite numbers retain integer representation. Nonfinite numerical options return an explicit input error.
/// Vectors flatten one-row or one-column matrices. An empty matrix `[]` means unavailable, so it clears an optional field.
fn batch_json_value(value: &BatchOptionValue) -> Result<serde_json::Value> {
    use serde_json::{Number, Value};
    Ok(match value {
        BatchOptionValue::Blank => Value::Null,
        BatchOptionValue::Boolean(value) => Value::Bool(*value),
        BatchOptionValue::Text(text) => Value::String(text.clone()),
        BatchOptionValue::Number(value) => {
            if !value.is_finite() {
                return Err(DesignOptError::InvalidInput(
                    "batch numerical options must be finite".into(),
                ));
            }
            if value.fract() == 0.0 && *value >= 0.0 && *value < u64::MAX as f64 {
                Value::Number(Number::from(*value as u64))
            } else if value.fract() == 0.0 && *value >= i64::MIN as f64 && *value < i64::MAX as f64
            {
                Value::Number(Number::from(*value as i64))
            } else {
                Value::Number(Number::from_f64(*value).ok_or_else(|| {
                    DesignOptError::InvalidInput("unrepresentable batch numerical option".into())
                })?)
            }
        }
        BatchOptionValue::Matrix(values) if values.is_empty() => Value::Null,
        BatchOptionValue::Matrix(values) => {
            let row = |values: Vec<f64>| {
                values
                    .into_iter()
                    .map(|value| batch_json_value(&BatchOptionValue::Number(value)))
                    .collect::<Result<Vec<_>>>()
                    .map(Value::Array)
            };
            if values.nrows() <= 1 || values.ncols() == 1 {
                row(values.iter().copied().collect())?
            } else {
                Value::Array(
                    values
                        .rows()
                        .into_iter()
                        .map(|values| row(values.to_vec()))
                        .collect::<Result<Vec<_>>>()?,
                )
            }
        }
        BatchOptionValue::Cells(rows) => {
            let row = |values: &[BatchOptionValue]| {
                values
                    .iter()
                    .map(batch_json_value)
                    .collect::<Result<Vec<_>>>()
                    .map(Value::Array)
            };
            if rows.len() == 1 {
                row(&rows[0])?
            } else {
                Value::Array(
                    rows.iter()
                        .map(|values| row(values))
                        .collect::<Result<Vec<_>>>()?,
                )
            }
        }
    })
}

/// Return a batch value whose enumerated text is replaced by the canonical choice name.
///
/// Input: the option name (a field or a dotted nested field) and the cell value. Output: for a text cell of an
/// enumerated option (`requirement_space`, `apply_leanness`, `trimming_order`, `leanness_order`, `trimming.passes`,
/// `trimming.order`, `trimming.leanness_order`, the `performance_scoring` policies, and the component shape
/// types), the canonical name that the
/// text names under the choice-name rule of `designopt_core::choice_names`; otherwise the value unchanged. Serde
/// then reads the canonical name, so a table matches choice names as DesignOptPy does. A text that names no choice
/// stays unchanged and fails in serde with the list of valid names.
fn canonical_batch_text(name: &str, value: &BatchOptionValue) -> BatchOptionValue {
    let BatchOptionValue::Text(text) = value else {
        return value.clone();
    };
    let canonical = match name.rsplit('.').next().unwrap_or(name) {
        "requirement_space" => {
            crate::RequirementSpace::from_name(text).map(|choice| choice.as_str())
        }
        "apply_leanness" => crate::LeannessPolicy::from_name(text).map(|choice| choice.as_str()),
        "trimming_order" | "leanness_order" | "order" => {
            crate::TrimmingOrderMode::from_name(text).map(|choice| choice.as_str())
        }
        "passes" => crate::TrimmingPasses::from_name(text).map(|choice| choice.as_str()),
        "good" => designopt_core::GoodScorePolicy::from_name(text).map(|choice| choice.as_str()),
        "bad" => designopt_core::BadScorePolicy::from_name(text).map(|choice| choice.as_str()),
        "shape_type" | "shape_type_exploration" | "shape_type_consolidation" => {
            designopt_core::choice!(text, ["simple", "advanced"])
        }
        _ => None,
    };
    BatchOptionValue::Text(canonical.map_or_else(|| text.clone(), str::to_owned))
}

/// Decode one literal into an existing typed field. Invalid types remain configuration errors.
fn decode_batch_option<T: serde::de::DeserializeOwned>(value: &BatchOptionValue) -> Result<T> {
    serde_json::from_value(batch_json_value(value)?).map_err(|error| {
        DesignOptError::InvalidInput(format!("invalid batch option value: {error}"))
    })
}

/// How one batch-table column sets the options of a workflow.
#[derive(Debug, Clone, Copy)]
enum TableColumn {
    /// Set one option field or dotted nested field. Blank inherits.
    Field(&'static str),
    /// One Boolean save column of a Rust retention field that several columns share.
    /// The field is true when at least one nonblank column of the group is true in the case,
    /// false when every nonblank column of the group is false, and inherited when all are blank.
    SaveGroup(&'static str),
    /// A Boolean save column for an array that DesignOptRs records do not hold.
    /// False or blank is accepted. True is an error, because the request cannot be honored.
    Unsupported,
    /// The component `candidate_sampler_options` name-value cell.
    CandidateSamplerOptions,
    /// A component shape column. `apply_component_shape_columns` decides all of them together.
    Shape,
    /// The `number_samples` column: one count, or a schedule vector. The workflow applies it after
    /// every other column, because a vector fills only the phase schedules that are still absent.
    NumberSamples,
    /// The `growth_adaptation` column: the exact policy text `linear`, `volume`, or `volume-conservative`.
    GrowthAdaptation,
    /// The `growth_adaptation_options` name-value cell. Its one key `minimum_growth_exponent` sets the field of
    /// the same name. The workflow applies it after every other column, because it needs the final policy.
    GrowthAdaptationOptions,
}

/// Columns that box and component tables share, with the option field that each one sets.
/// Column names are the option names of DesignOptPy, compared exactly (case-sensitive, no trimming).
/// These columns have the same meaning in DesignOptPy. `growth_adaptation` takes the policy names
/// `linear`, `volume`, and `volume-conservative`, which DesignOptPy maps to its three built-in policies.
/// `growth_adaptation_options` holds the keyword `minimum_growth_exponent` of the two volume policies.
/// A column that holds a function has no text form. Input text never resolves executable functions.
/// Use `prepare_batch_cases` with a caller-owned registry for those.
const SHARED_COLUMNS: &[(&str, TableColumn)] = &[
    ("requirement_space", TableColumn::Field("requirement_space")),
    ("apply_leanness", TableColumn::Field("apply_leanness")),
    ("number_samples", TableColumn::NumberSamples),
    (
        "exploration_samples",
        TableColumn::Field("exploration_samples"),
    ),
    (
        "consolidation_samples",
        TableColumn::Field("consolidation_samples"),
    ),
    ("growth_rate", TableColumn::Field("growth_rate")),
    ("adaptive_growth", TableColumn::Field("adaptive_growth")),
    (
        "do_not_adapt_on_full_purity",
        TableColumn::Field("do_not_adapt_on_full_purity"),
    ),
    (
        "minimum_growth_rate",
        TableColumn::Field("minimum_growth_rate"),
    ),
    (
        "maximum_growth_rate",
        TableColumn::Field("maximum_growth_rate"),
    ),
    (
        "minimum_purity_for_adaptation",
        TableColumn::Field("minimum_purity_for_adaptation"),
    ),
    (
        "maximum_purity_for_adaptation",
        TableColumn::Field("maximum_purity_for_adaptation"),
    ),
    (
        "minimum_growth_factor",
        TableColumn::Field("minimum_growth_factor"),
    ),
    (
        "maximum_growth_factor",
        TableColumn::Field("maximum_growth_factor"),
    ),
    ("growth_adaptation", TableColumn::GrowthAdaptation),
    (
        "growth_adaptation_options",
        TableColumn::GrowthAdaptationOptions,
    ),
    (
        "target_accepted_fraction",
        TableColumn::Field("target_accepted_fraction"),
    ),
    (
        "minimum_purity_reset",
        TableColumn::Field("minimum_purity_reset"),
    ),
    (
        "exploration_geometry_tolerance",
        TableColumn::Field("exploration_geometry_tolerance"),
    ),
    (
        "exploration_purity",
        TableColumn::Field("exploration_purity"),
    ),
    (
        "consolidation_purity",
        TableColumn::Field("consolidation_purity"),
    ),
    (
        "maximum_iterations",
        TableColumn::Field("maximum_iterations"),
    ),
    (
        "maximum_exploration_iterations",
        TableColumn::Field("maximum_exploration_iterations"),
    ),
    (
        "maximum_consolidation_iterations",
        TableColumn::Field("maximum_consolidation_iterations"),
    ),
    (
        "maximum_function_evaluations",
        TableColumn::Field("maximum_function_evaluations"),
    ),
    (
        "maximum_exploration_evaluations",
        TableColumn::Field("maximum_exploration_evaluations"),
    ),
    (
        "maximum_consolidation_evaluations",
        TableColumn::Field("maximum_consolidation_evaluations"),
    ),
    (
        "fixed_exploration_iterations",
        TableColumn::Field("fixed_exploration_iterations"),
    ),
    (
        "fixed_consolidation_iterations",
        TableColumn::Field("fixed_consolidation_iterations"),
    ),
    ("trimming_passes", TableColumn::Field("trimming.passes")),
    (
        "maximum_trimming_passes",
        TableColumn::Field("trimming.maximum_passes"),
    ),
    (
        "save_geometry_change",
        TableColumn::Field("save_geometry_change"),
    ),
    (
        "save_evaluation_metadata",
        TableColumn::Field("save_evaluation_metadata"),
    ),
];

/// Box-only columns. `save_labels` holds the five label and score arrays together.
const BOX_COLUMNS: &[(&str, TableColumn)] = &[
    ("trimming_slack", TableColumn::Field("trimming.slack")),
    ("trimming_order", TableColumn::Field("trimming_order")),
    ("leanness_order", TableColumn::Field("leanness_order")),
    (
        "save_evaluated_samples",
        TableColumn::Field("save_evaluated_samples"),
    ),
    ("save_evaluation", TableColumn::Field("save_evaluation")),
    ("save_design_score", TableColumn::SaveGroup("save_labels")),
    (
        "save_is_good_performance",
        TableColumn::SaveGroup("save_labels"),
    ),
    (
        "save_is_physically_feasible",
        TableColumn::SaveGroup("save_labels"),
    ),
    ("save_is_acceptable", TableColumn::SaveGroup("save_labels")),
    ("save_is_useful", TableColumn::SaveGroup("save_labels")),
    (
        "save_candidate_box_before_trim",
        TableColumn::Field("save_candidate_box_before_trim"),
    ),
    (
        "save_candidate_box_after_trim",
        TableColumn::Field("save_candidate_box_after_trim"),
    ),
];

/// Component-only columns. `retain_evaluations` holds the deficits, scores, and labels together,
/// and `retain_regions` holds the candidate regions before and after trimming.
/// The padding columns map to the padding schedules. The scalar `maximum_padding` field has no column.
const COMPONENT_COLUMNS: &[(&str, TableColumn)] = &[
    ("trimming_order", TableColumn::Field("trimming.order")),
    (
        "leanness_order",
        TableColumn::Field("trimming.leanness_order"),
    ),
    (
        "minimum_padding",
        TableColumn::Field("minimum_padding_schedule"),
    ),
    (
        "maximum_padding",
        TableColumn::Field("maximum_padding_schedule"),
    ),
    ("use_padding", TableColumn::Field("use_padding")),
    (
        "shape_samples_useful_exploration",
        TableColumn::Field("shape_samples_useful_exploration"),
    ),
    (
        "shape_samples_useful_consolidation",
        TableColumn::Field("shape_samples_useful_consolidation"),
    ),
    (
        "reuse_previous_samples",
        TableColumn::Field("reuse_previous_samples"),
    ),
    (
        "maximum_sampler_evaluations",
        TableColumn::Field("sampling.maximum_evaluations"),
    ),
    (
        "candidate_sampler_options",
        TableColumn::CandidateSamplerOptions,
    ),
    (
        "save_trimming_diagnostics",
        TableColumn::Field("trimming.retain_diagnostics"),
    ),
    (
        "defer_leanness_updates",
        TableColumn::Field("trimming.defer_leanness_updates"),
    ),
    (
        "save_evaluated_samples",
        TableColumn::Field("retain_samples"),
    ),
    (
        "save_evaluation",
        TableColumn::SaveGroup("retain_evaluations"),
    ),
    (
        "save_design_score",
        TableColumn::SaveGroup("retain_evaluations"),
    ),
    (
        "save_is_good_performance",
        TableColumn::SaveGroup("retain_evaluations"),
    ),
    (
        "save_is_physically_feasible",
        TableColumn::SaveGroup("retain_evaluations"),
    ),
    (
        "save_is_acceptable",
        TableColumn::SaveGroup("retain_evaluations"),
    ),
    (
        "save_is_useful",
        TableColumn::SaveGroup("retain_evaluations"),
    ),
    (
        "save_padding_samples",
        TableColumn::Field("retain_padding_samples"),
    ),
    ("save_sampling_box_before_trim", TableColumn::Unsupported),
    ("save_sampling_box_after_trim", TableColumn::Unsupported),
    (
        "save_candidate_regions_before_trim",
        TableColumn::SaveGroup("retain_regions"),
    ),
    (
        "save_candidate_regions_after_trim",
        TableColumn::SaveGroup("retain_regions"),
    ),
    ("use_shape_samples_exploration", TableColumn::Shape),
    ("use_shape_samples_consolidation", TableColumn::Shape),
    ("shape_type", TableColumn::Shape),
    ("shape_type_exploration", TableColumn::Shape),
    ("shape_type_consolidation", TableColumn::Shape),
];

/// Option fields of a cap. `Inf` in the table means no limit, so the field becomes `None`.
/// DesignOptPy reads `Inf` the same way for the three evaluation caps, `maximum_trimming_passes`,
/// `maximum_sampler_evaluations`, and `maximum_refill_batch_size` inside `candidate_sampler_options`
/// (the field `sampling.maximum_refill_batch_size`). `maximum_batches` is not a cap of this kind: DesignOptPy has no
/// unlimited batch count, so both readers require a finite positive integer there.
const CAP_FIELDS: &[&str] = &[
    "maximum_function_evaluations",
    "maximum_exploration_evaluations",
    "maximum_consolidation_evaluations",
    "trimming.maximum_passes",
    "sampling.maximum_evaluations",
    "sampling.maximum_refill_batch_size",
];

/// The column set of one workflow, used for lookups and error messages.
struct TableWorkflow {
    /// Workflow name in error messages, `box` or `component`.
    name: &'static str,
    /// Columns that only this workflow accepts. `SHARED_COLUMNS` holds the others.
    columns: &'static [(&'static str, TableColumn)],
}

/// Box table columns.
const BOX_TABLE: TableWorkflow = TableWorkflow {
    name: "box",
    columns: BOX_COLUMNS,
};

/// Component table columns.
const COMPONENT_TABLE: TableWorkflow = TableWorkflow {
    name: "component",
    columns: COMPONENT_COLUMNS,
};

impl TableWorkflow {
    /// Return how `column` sets the options of this workflow, or `None` for an unknown column.
    fn column(&self, column: &str) -> Option<TableColumn> {
        self.columns
            .iter()
            .chain(SHARED_COLUMNS)
            .find(|(name, _)| *name == column)
            .map(|(_, kind)| *kind)
    }
}

/// Read a name-value cell as name and value pairs. A later repeated name replaces the earlier one.
/// Two forms are accepted: one row of alternating names and values, `{'a',1,'b',2}`,
/// or rows of exactly two entries, `{'a',1;'b',2}`. Names are text and compare exactly.
fn batch_name_value_pairs(value: &BatchOptionValue) -> Result<Vec<(String, &BatchOptionValue)>> {
    let BatchOptionValue::Cells(rows) = value else {
        return Err(DesignOptError::InvalidInput(
            "the value must be a name-value cell".into(),
        ));
    };
    let entries: Vec<&BatchOptionValue> = match rows.as_slice() {
        [row] if row.len() % 2 == 0 => row.iter().collect(),
        rows if rows.iter().all(|row| row.len() == 2) => rows.iter().flatten().collect(),
        _ => {
            return Err(DesignOptError::InvalidInput(
                "a name-value cell must be one row of pairs or rows of two entries".into(),
            ));
        }
    };
    let mut pairs: Vec<(String, &BatchOptionValue)> = Vec::new();
    for pair in entries.chunks(2) {
        let BatchOptionValue::Text(name) = pair[0] else {
            return Err(DesignOptError::InvalidInput(
                "each name of a name-value cell must be text".into(),
            ));
        };
        pairs.retain(|(earlier, _)| earlier != name);
        pairs.push((name.clone(), pair[1]));
    }
    Ok(pairs)
}

/// Convert a name-value cell into a configuration keyed by its names, as one table row holds it.
/// The cell is one row of alternating names and values, `{'a',1,'b',2}`, or rows of exactly two entries,
/// `{'a',1;'b',2}`. Names are text and compare exactly. A later repeated name replaces the earlier one.
/// `{}` gives an empty configuration. Any other value, such as text or a matrix, is an input error.
/// The X-Ray `optimization_options` cell uses this form with box batch-table column names.
pub fn name_value_configuration(value: &BatchOptionValue) -> Result<BatchConfiguration> {
    Ok(batch_name_value_pairs(value)?
        .into_iter()
        .map(|(name, value)| (name, value.clone()))
        .collect())
}

/// Read one Boolean save column. Numbers and text other than the literals `true` and `false` are errors.
fn batch_flag(value: &BatchOptionValue) -> Result<bool> {
    match value {
        BatchOptionValue::Boolean(flag) => Ok(*flag),
        _ => Err(DesignOptError::InvalidInput(
            "the value must be true or false".into(),
        )),
    }
}

/// Return the count of a number that is a finite whole number of at least 1, or `None` for any other value.
/// Input domain: any literal value. Output domain: `1..usize::MAX`. `Inf`, NaN, 0, fractions, and text give `None`.
fn positive_count(value: &BatchOptionValue) -> Option<usize> {
    match value {
        BatchOptionValue::Number(number)
            if number.is_finite()
                && *number >= 1.0
                && number.fract() == 0.0
                && *number < usize::MAX as f64 =>
        {
            Some(*number as usize)
        }
        _ => None,
    }
}

/// The value of a `number_samples` cell, with the meaning of DesignOptPy `CommonSsoOptions.number_samples`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SampleCount {
    /// One sample count for every iteration of both phases.
    Scalar(usize),
    /// A nonempty schedule. The zero-based iteration of a phase indexes it, and the last entry repeats.
    Schedule(Vec<usize>),
}

/// Read a `number_samples` cell as one count or a schedule vector.
///
/// A scalar is a finite whole number of at least 1. A vector is a numeric matrix with one row or one column,
/// such as `[2 4]`, `[2;4]`, or `[5]`, or a one-row cell of numbers, such as `{2,4}`. Each entry is a finite
/// whole number of at least 1. `[]` fails, because `number_samples` has no unset value. A matrix with several
/// rows and columns, a cell with several rows, text, a Boolean, 0, a negative or fractional entry, `Inf`, and NaN fail.
fn batch_sample_count(value: &BatchOptionValue) -> Result<SampleCount> {
    let invalid = || {
        DesignOptError::InvalidInput(
            "number_samples must be a positive integer or a one-row or one-column vector of positive integers, such as [2 4]".into(),
        )
    };
    match value {
        BatchOptionValue::Number(_) => positive_count(value)
            .map(SampleCount::Scalar)
            .ok_or_else(invalid),
        BatchOptionValue::Matrix(values)
            if !values.is_empty() && (values.nrows() == 1 || values.ncols() == 1) =>
        {
            values
                .iter()
                .map(|entry| positive_count(&BatchOptionValue::Number(*entry)).ok_or_else(invalid))
                .collect::<Result<Vec<_>>>()
                .map(SampleCount::Schedule)
        }
        BatchOptionValue::Cells(rows) if rows.len() == 1 && !rows[0].is_empty() => rows[0]
            .iter()
            .map(|entry| positive_count(entry).ok_or_else(invalid))
            .collect::<Result<Vec<_>>>()
            .map(SampleCount::Schedule),
        _ => Err(invalid()),
    }
}

/// Read a `growth_adaptation` cell. The value is the exact, case-sensitive text `linear`, `volume`, or
/// `volume-conservative`. `[]` selects the default `volume` policy, as `None` does in DesignOptPy.
/// Any other text, a number, a Boolean, or a cell fails with an error that lists the three names.
fn batch_growth_adaptation(value: &BatchOptionValue) -> Result<GrowthAdaptation> {
    let policy = match value {
        BatchOptionValue::Matrix(values) if values.is_empty() => Some(GrowthAdaptation::Volume),
        BatchOptionValue::Text(name) => GrowthAdaptation::from_name(name),
        _ => None,
    };
    policy.ok_or_else(|| {
        DesignOptError::InvalidInput(
            "growth_adaptation must be one of 'linear', 'volume', 'volume-conservative', or [] for volume".into(),
        )
    })
}

/// Read a `growth_adaptation_options` name-value cell, such as `{'minimum_growth_exponent',2}`.
///
/// Output: the minimum growth exponent of the cell, or `None` for a cell without keys (`{}`).
/// The only key is `minimum_growth_exponent`, a finite positive number. Another key fails with
/// `unknown growth_adaptation option: <name>`. DesignOptPy binds the same key to its volume policy
/// and checks it only at the first growth update; this reader checks it before the first case runs.
fn batch_growth_adaptation_options(value: &BatchOptionValue) -> Result<Option<f64>> {
    let mut exponent = None;
    for (name, item) in batch_name_value_pairs(value)? {
        if name != "minimum_growth_exponent" {
            return Err(DesignOptError::InvalidInput(format!(
                "unknown growth_adaptation option: {name}"
            )));
        }
        let BatchOptionValue::Number(number) = item else {
            return Err(DesignOptError::InvalidInput(
                "minimum_growth_exponent must be finite and positive".into(),
            ));
        };
        crate::models::validate_minimum_growth_exponent(*number)?;
        exponent = Some(*number);
    }
    Ok(exponent)
}

/// Set the minimum growth exponent of a `growth_adaptation_options` cell after every other column is applied.
///
/// Inputs: the exponent of the cell (`None` sets nothing), the resulting growth policy of the case, which
/// comes from the case or from the fixed options, and the field to set. The exponent exists only for the two
/// volume policies, so `Linear` fails with `minimum_growth_exponent needs the volume or volume-conservative policy`.
/// The error names the column.
fn apply_growth_adaptation_options(
    exponent: Option<f64>,
    policy: GrowthAdaptation,
    field: &mut f64,
) -> Result<()> {
    let Some(exponent) = exponent else {
        return Ok(());
    };
    if policy == GrowthAdaptation::Linear {
        return Err(DesignOptError::InvalidInput(
            "batch table column 'growth_adaptation_options': minimum_growth_exponent needs the volume or volume-conservative policy".into(),
        ));
    }
    *field = exponent;
    Ok(())
}

/// Column values that a workflow decides after every column of a case is applied.
/// Returning them keeps the result independent of the sorted column order.
struct CaseColumns<'a> {
    /// The nonblank component shape columns. `apply_component_shape_columns` decides them together.
    shapes: BTreeMap<&'a str, &'a BatchOptionValue>,
    /// The nonblank `number_samples` value.
    number_samples: Option<SampleCount>,
    /// The minimum growth exponent of a nonblank `growth_adaptation_options` cell.
    /// `apply_growth_adaptation_options` sets it once the growth policy of the case is known.
    minimum_growth_exponent: Option<f64>,
}

/// Apply every column of one case through the column table of `workflow`.
///
/// The name check comes first and covers blank cells too, so a misspelled column always fails.
/// Blank cells then inherit the fixed options. A nonblank `[]` clears an optional field.
/// Save groups follow the order-independent rule of `TableColumn::SaveGroup`.
/// `apply_field` sets one Rust field. The returned columns hold the nonblank shape columns and the
/// `number_samples` value, which the workflow decides after all other columns. Errors name the column.
fn apply_table_case<'a, O>(
    options: &mut O,
    configuration: &'a BatchConfiguration,
    workflow: &TableWorkflow,
    apply_field: fn(&mut O, &str, &BatchOptionValue) -> Result<()>,
) -> Result<CaseColumns<'a>> {
    let set = |options: &mut O, field: &str, value: &BatchOptionValue| {
        let number =
            |target: f64| matches!(value, BatchOptionValue::Number(number) if *number == target);
        if CAP_FIELDS.contains(&field) && number(f64::INFINITY) {
            // An empty value clears the optional cap, so `Inf` removes the limit.
            let unavailable = BatchOptionValue::Matrix(ndarray::Array2::zeros((0, 0)));
            apply_field(options, field, &unavailable)
        } else if field == "sampling.maximum_evaluations" && number(0.0) {
            // A zero proposal cap can only stop the run at the first sampler call.
            // DesignOptPy rejects it before model work, so the table reader rejects it too.
            Err(DesignOptError::InvalidInput(
                "maximum_sampler_evaluations must be a positive integer, Inf, or []".into(),
            ))
        } else {
            apply_field(options, field, value)
        }
    };
    let annotate = |column: &str, error: DesignOptError| match error {
        DesignOptError::InvalidInput(message) => {
            DesignOptError::InvalidInput(format!("batch table column '{column}': {message}"))
        }
        other => other,
    };
    let mut columns = Vec::with_capacity(configuration.len());
    for (column, value) in configuration {
        // DesignOptPy reads this column as the record threshold of a run. Native runs have no such option.
        if column == "logging_level" {
            return Err(DesignOptError::InvalidInput(
                "batch table column 'logging_level' has no DesignOptRs option: native runs write records through the log facade, and the application selects them".into(),
            ));
        }
        let kind = workflow.column(column).ok_or_else(|| {
            DesignOptError::InvalidInput(format!(
                "unknown batch table column '{column}' for {} options",
                workflow.name
            ))
        })?;
        columns.push((column.as_str(), kind, value));
    }
    let mut groups: BTreeMap<&str, Option<bool>> = BTreeMap::new();
    let mut shapes = BTreeMap::new();
    let mut number_samples = None;
    let mut minimum_growth_exponent = None;
    for (column, kind, value) in columns {
        if matches!(value, BatchOptionValue::Blank) {
            continue;
        }
        let result = match kind {
            TableColumn::Field(field) => set(options, field, value),
            TableColumn::SaveGroup(field) => batch_flag(value).map(|flag| {
                let state = groups.entry(field).or_insert(None);
                *state = Some(state.unwrap_or(false) || flag);
            }),
            TableColumn::Unsupported => batch_flag(value).and_then(|flag| {
                if flag {
                    Err(DesignOptError::InvalidInput(
                        "DesignOptRs results do not hold this array, so the column must be false or blank".into(),
                    ))
                } else {
                    Ok(())
                }
            }),
            TableColumn::CandidateSamplerOptions => {
                batch_name_value_pairs(value).and_then(|pairs| {
                    pairs.into_iter().try_for_each(|(name, item)| match name.as_str() {
                        // DesignOptPy has no unlimited batch count, and a rejection sampler without a
                        // batch cap need not end on an empty region. So the cap is a finite positive integer.
                        "maximum_batches" => {
                            let count = positive_count(item).ok_or_else(|| {
                                DesignOptError::InvalidInput(
                                    "maximum_batches must be a finite positive integer; Inf and [] are not valid, because the batch count needs a cap".into(),
                                )
                            })?;
                            apply_field(
                                options,
                                "sampling.maximum_batches",
                                &BatchOptionValue::Number(count as f64),
                            )
                        }
                        // `Inf` and `[]` mean no cap: one batch holds the requested row count.
                        "maximum_refill_batch_size" => {
                            if matches!(item, BatchOptionValue::Number(number) if *number == 0.0) {
                                return Err(DesignOptError::InvalidInput(
                                    "maximum_refill_batch_size must be a positive integer, Inf, or []".into(),
                                ));
                            }
                            set(options, "sampling.maximum_refill_batch_size", item)
                        }
                        _ => Err(DesignOptError::InvalidInput(format!(
                            "unknown option '{name}'; the keys are maximum_batches and maximum_refill_batch_size"
                        ))),
                    })
                })
            }
            TableColumn::Shape => {
                shapes.insert(column, value);
                Ok(())
            }
            TableColumn::NumberSamples => batch_sample_count(value).map(|count| {
                number_samples = Some(count);
            }),
            TableColumn::GrowthAdaptation => batch_growth_adaptation(value).and_then(|policy| {
                apply_field(
                    options,
                    "growth_adaptation",
                    &BatchOptionValue::Text(policy.as_str().into()),
                )
            }),
            TableColumn::GrowthAdaptationOptions => {
                batch_growth_adaptation_options(value).map(|exponent| {
                    minimum_growth_exponent = exponent;
                })
            }
        };
        result.map_err(|error| annotate(column, error))?;
    }
    for (field, state) in groups {
        if let Some(flag) = state {
            apply_field(options, field, &BatchOptionValue::Boolean(flag))?;
        }
    }
    Ok(CaseColumns {
        shapes,
        number_samples,
        minimum_growth_exponent,
    })
}

/// Set one box option field or dotted nested field through the Serde names of the option record.
/// Unknown fields reject. Policy strings name a choice under the choice-name rule (see `canonical_batch_text`), such
/// as `full`, `Omega2`, or `never`.
fn apply_box_batch_option(
    options: &mut BoxSsoOptions,
    name: &str,
    value: &BatchOptionValue,
) -> Result<()> {
    let value = &canonical_batch_text(name, value);
    let mut record = serde_json::to_value(&*options).map_err(|error| {
        DesignOptError::InvalidInput(format!("serialize box batch options: {error}"))
    })?;
    let mut field = &mut record;
    for part in name.split('.') {
        field = field
            .as_object_mut()
            .and_then(|record| record.get_mut(part))
            .ok_or_else(|| {
                DesignOptError::InvalidInput(format!("box options have no field '{name}'"))
            })?;
    }
    // `[]` is the only empty schedule, as in DesignOptPy. An empty cell `{}` is no vector.
    if field.is_array() && matches!(value, BatchOptionValue::Cells(rows) if rows.is_empty()) {
        return Err(DesignOptError::InvalidInput(format!(
            "box batch option '{name}': {{}} is not a schedule; use [] for no schedule"
        )));
    }
    let supplied = batch_json_value(value)?;
    // A sample schedule is a vector. One number is its one entry, and `[]` is the empty schedule.
    *field = match (field.is_array(), supplied) {
        (true, serde_json::Value::Null) => serde_json::Value::Array(Vec::new()),
        (true, number @ serde_json::Value::Number(_)) => serde_json::Value::Array(vec![number]),
        (_, supplied) => supplied,
    };
    *options = serde_json::from_value(record).map_err(|error| {
        DesignOptError::InvalidInput(format!("invalid box batch option '{name}': {error}"))
    })?;
    Ok(())
}

/// Prepare native box options from table configurations and a caller's fixed defaults.
/// Nonblank case values override `fixed`; blank cells inherit it. Validate every case before returning any run-ready records.
/// Columns are the box option names of DesignOptPy, compared exactly.
/// An unknown column is an error, even when all its cells are blank, and so is a component-only column.
/// Each case goes through `prepare_box_options`.
pub fn prepare_box_batch_cases(
    cases: &[BatchCase<BatchConfiguration>],
    fixed: &BoxSsoOptions,
) -> Result<Vec<BatchCase<BoxSsoOptions>>> {
    prepare_table_cases(cases, fixed, |options, configuration| {
        *options = prepare_box_options(configuration, fixed)?;
        Ok(())
    })
}

/// Apply one box configuration over `fixed` and return validated options.
///
/// Input: a configuration keyed by box batch-table column names, as one row of a box table or the X-Ray
/// `optimization_options` cell holds it. Output: a copy of `fixed` with each nonblank value applied, or an
/// input error that names the column. A box table and the X-Ray cell use this one code path, so a name and a
/// value mean the same in both.
///
/// A scalar `number_samples` sets `number_samples`. A `number_samples` vector is a schedule with the meaning
/// of DesignOptPy: after every column is applied, it fills `exploration_samples` and `consolidation_samples`
/// where each is still empty, and `number_samples` becomes its first entry. A phase with its own schedule keeps it.
/// `BoxSsoOptions` needs no extra field, because its phase schedules already hold the plan.
pub fn prepare_box_options(
    configuration: &BatchConfiguration,
    fixed: &BoxSsoOptions,
) -> Result<BoxSsoOptions> {
    let mut options = fixed.clone();
    let columns = apply_table_case(
        &mut options,
        configuration,
        &BOX_TABLE,
        apply_box_batch_option,
    )?;
    apply_growth_adaptation_options(
        columns.minimum_growth_exponent,
        options.growth_adaptation,
        &mut options.minimum_growth_exponent,
    )?;
    match columns.number_samples {
        Some(SampleCount::Scalar(count)) => options.number_samples = count,
        Some(SampleCount::Schedule(counts)) => {
            for phase in [
                &mut options.exploration_samples,
                &mut options.consolidation_samples,
            ] {
                if phase.is_empty() {
                    phase.clone_from(&counts);
                }
            }
            options.number_samples = counts[0];
        }
        None => {}
    }
    options.validate()?;
    Ok(options)
}

/// Read a component count schedule from a finite nonnegative scalar or nonempty integer vector. `[]` clears it.
fn batch_count_schedule(value: &BatchOptionValue) -> Result<Option<ComponentCountSchedule>> {
    Ok(match value {
        BatchOptionValue::Matrix(values) if values.is_empty() => None,
        BatchOptionValue::Number(_) => {
            Some(ComponentCountSchedule::Fixed(decode_batch_option(value)?))
        }
        _ => Some(ComponentCountSchedule::Values(decode_batch_option(value)?)),
    })
}

/// Assign ordinary typed component fields. Distinct geometry policies remain explicit below.
macro_rules! assign_component_batch_fields {
    ($options:ident, $name:ident, $value:ident, $( $($field:ident).+ ),+ $(,)?) => {
        $(if $name == stringify!($($field).+).replace(' ', "") { $options.$($field).+ = decode_batch_option($value)?; return Ok(()); })+
    };
}

/// Set one component option field. Algorithms held in closures use `prepare_batch_cases` instead. Input text never resolves executable functions.
/// The shape fields are not set here. `apply_component_shape_columns` decides them from all shape columns of a case.
fn apply_component_batch_option(
    options: &mut ComponentSsoOptions,
    name: &str,
    value: &BatchOptionValue,
) -> Result<()> {
    let value = &canonical_batch_text(name, value);
    assign_component_batch_fields!(
        options,
        name,
        value,
        maximum_iterations,
        maximum_exploration_iterations,
        maximum_consolidation_iterations,
        maximum_function_evaluations,
        maximum_exploration_evaluations,
        maximum_consolidation_evaluations,
        fixed_exploration_iterations,
        fixed_consolidation_iterations,
        consolidation_purity,
        exploration_purity,
        exploration_geometry_tolerance,
        do_not_adapt_on_full_purity,
        minimum_purity_for_adaptation,
        maximum_purity_for_adaptation,
        minimum_growth_factor,
        maximum_growth_factor,
        growth_adaptation,
        apply_leanness,
        use_padding,
        shape_samples_useful_exploration,
        shape_samples_useful_consolidation,
        reuse_previous_samples,
        retain_padding_samples,
        retain_regions,
        retain_samples,
        retain_evaluations,
        save_evaluation_metadata,
        save_geometry_change,
        requirement_space,
        growth_rate,
        adaptive_growth,
        minimum_growth_rate,
        maximum_growth_rate,
        target_accepted_fraction,
        minimum_purity_reset,
        sampling.maximum_evaluations,
        sampling.maximum_batches,
        sampling.maximum_refill_batch_size,
        trimming.passes,
        trimming.order,
        trimming.leanness_order,
        trimming.maximum_passes,
        trimming.retain_diagnostics,
        trimming.defer_leanness_updates,
    );
    match name {
        "exploration_samples" => options.exploration_samples = batch_count_schedule(value)?,
        "consolidation_samples" => options.consolidation_samples = batch_count_schedule(value)?,
        // `[]` means no padding limit, as `None` does in DesignOptPy. It also clears the scalar field
        // that a schedule of `None` falls back to, so a fixed scalar limit does not return.
        "minimum_padding_schedule" => {
            options.minimum_padding_schedule = batch_count_schedule(value)?;
            if options.minimum_padding_schedule.is_none() {
                options.minimum_padding = 0;
            }
        }
        "maximum_padding_schedule" => {
            options.maximum_padding_schedule = batch_count_schedule(value)?;
            if options.maximum_padding_schedule.is_none() {
                options.maximum_padding = None;
            }
        }
        _ => {
            return Err(DesignOptError::InvalidInput(format!(
                "component options have no field '{name}'"
            )));
        }
    }
    Ok(())
}

/// Decide the shape rows of both phases from the nonblank shape columns of one case.
///
/// A nonblank `shape_type` sets both phase types. It overrides `shape_type_exploration` and
/// `shape_type_consolidation`, whatever the column order. `[]` in `shape_type` means no override.
/// For each phase, a true `use_shape_samples_<phase>` turns the shape rows on, and a false one turns them off.
/// Without that column, the rows keep the on or off state of the fixed options. A type column never turns rows on or off.
/// While the rows are on, the type of the phase is `shape_type`, else `shape_type_<phase>`, else the fixed type,
/// else the `ComponentSsoOptions` default of the phase (`advanced` in exploration, `simple` in consolidation).
/// Type values are exactly `advanced` or `simple`. This is the DesignOptPy rule.
/// One Rust field holds the type and the on or off state, so a field that is `None` holds no fixed type.
/// When the fixed options remove the rows and the case turns them on without a type, the phase default applies.
/// DesignOptPy uses its separate fixed type there, which is the same default unless an API caller set another type.
fn apply_component_shape_columns(
    options: &mut ComponentSsoOptions,
    shapes: &BTreeMap<&str, &BatchOptionValue>,
) -> Result<()> {
    use crate::components::ComponentShapeType;
    let annotate = |column: &str, error: DesignOptError| match error {
        DesignOptError::InvalidInput(message) => {
            DesignOptError::InvalidInput(format!("batch table column '{column}': {message}"))
        }
        other => other,
    };
    let shape_type = |column: &str| -> Result<Option<ComponentShapeType>> {
        match shapes.get(column) {
            None => Ok(None),
            Some(BatchOptionValue::Matrix(values))
                if values.is_empty() && column == "shape_type" =>
            {
                Ok(None)
            }
            Some(value) => decode_batch_option(&canonical_batch_text(column, value))
                .map(Some)
                .map_err(|error| annotate(column, error)),
        }
    };
    let use_shapes = |column: &str| -> Result<Option<bool>> {
        shapes
            .get(column)
            .map(|value| batch_flag(value).map_err(|error| annotate(column, error)))
            .transpose()
    };
    let common = shape_type("shape_type")?;
    let phases = [
        (
            shape_type("shape_type_exploration")?,
            use_shapes("use_shape_samples_exploration")?,
            &mut options.shape_exploration,
            ComponentShapeType::Advanced,
        ),
        (
            shape_type("shape_type_consolidation")?,
            use_shapes("use_shape_samples_consolidation")?,
            &mut options.shape_consolidation,
            ComponentShapeType::Simple,
        ),
    ];
    for (phase_type, use_shapes, field, default) in phases {
        let given = common.or(phase_type);
        *field = match use_shapes {
            Some(false) => None,
            Some(true) => Some(given.or(*field).unwrap_or(default)),
            // A type applies only while the fixed rows are on. It does not turn removed rows back on.
            None => field.map(|fixed| given.unwrap_or(fixed)),
        };
    }
    Ok(())
}

/// Prepare native component options, preserving defaults, explicit phase allocations, and typed measurement policies.
/// Blank cells inherit `fixed`. Columns are the component option names of DesignOptPy, compared exactly.
/// An unknown column is an error, even when all its cells are blank, and so is a box-only column.
/// Scalar or vector schedules retain their fixed or repeat-last behavior. Every completed options record is validated.
/// A scalar `number_samples` sets `number_samples` and clears a fixed `sample_schedule`, so the scalar applies as in
/// DesignOptPy. A `number_samples` vector becomes `sample_schedule`, and `number_samples` becomes its first entry.
/// Phase schedules (`exploration_samples`, `consolidation_samples`) keep precedence over both.
pub fn prepare_component_batch_cases(
    cases: &[BatchCase<BatchConfiguration>],
    fixed: &ComponentSsoOptions,
) -> Result<Vec<BatchCase<ComponentSsoOptions>>> {
    prepare_table_cases(cases, fixed, |options, configuration| {
        let columns = apply_table_case(
            options,
            configuration,
            &COMPONENT_TABLE,
            apply_component_batch_option,
        )?;
        apply_component_shape_columns(options, &columns.shapes)?;
        apply_growth_adaptation_options(
            columns.minimum_growth_exponent,
            options.growth_adaptation,
            &mut options.minimum_growth_exponent,
        )?;
        match columns.number_samples {
            Some(SampleCount::Scalar(count)) => {
                options.number_samples = count;
                options.sample_schedule = None;
            }
            Some(SampleCount::Schedule(counts)) => {
                options.number_samples = counts[0];
                options.sample_schedule = Some(ComponentCountSchedule::Values(counts));
            }
            None => {}
        }
        options.validate()
    })
}

/// Prepare every case of a table through `apply`, which receives a fresh copy of `fixed`.
/// Validate identifiers and references first. Errors name the case.
fn prepare_table_cases<O: Clone>(
    cases: &[BatchCase<BatchConfiguration>],
    fixed: &O,
    mut apply: impl FnMut(&mut O, &BatchConfiguration) -> Result<()>,
) -> Result<Vec<BatchCase<O>>> {
    validate_batch_cases(cases, |_| Ok(()))?;
    cases
        .iter()
        .map(|case| {
            let mut options = fixed.clone();
            apply(&mut options, &case.options).map_err(|error| annotate_case(error, &case.id))?;
            Ok(BatchCase {
                id: case.id.clone(),
                reference_id: case.reference_id.clone(),
                options,
            })
        })
        .collect()
}

/// Convert a literal to the shared IO representation before formatting it.
/// Check copy size and nesting before cloning caller-owned matrices, text, and cell arrays.
fn shared_batch_literal(
    value: &BatchOptionValue,
    limits: &LiteralLimits,
    depth: usize,
    used: &mut usize,
) -> Result<SpreadsheetValue> {
    if depth > limits.max_depth {
        return Err(DesignOptError::InvalidInput(
            "batch output literal exceeds its nesting-depth limit".into(),
        ));
    }
    let scalars = match value {
        BatchOptionValue::Matrix(values) => values.len(),
        BatchOptionValue::Cells(_) => 0,
        _ => 1,
    };
    *used = used
        .checked_add(scalars)
        .filter(|count| *count <= limits.max_elements)
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "batch output literal exceeds its scalar-element limit".into(),
            )
        })?;
    Ok(match value {
        BatchOptionValue::Blank => {
            return Err(DesignOptError::InvalidInput(
                "blank inheritance is only valid for a complete option cell".into(),
            ));
        }
        BatchOptionValue::Number(value) => SpreadsheetValue::Number(*value),
        BatchOptionValue::Boolean(value) => SpreadsheetValue::Bool(*value),
        BatchOptionValue::Text(value) => {
            if value.len() > limits.max_text_bytes {
                return Err(DesignOptError::InvalidInput(
                    "batch output literal exceeds its text-byte limit".into(),
                ));
            }
            SpreadsheetValue::Text(value.clone())
        }
        BatchOptionValue::Matrix(values) => SpreadsheetValue::Matrix(values.clone()),
        BatchOptionValue::Cells(rows) => {
            if rows.len() > limits.max_text_bytes
                || rows.iter().any(|row| {
                    row.is_empty()
                        || row.len() > limits.max_text_bytes
                        || row.len() != rows[0].len()
                })
            {
                return Err(DesignOptError::InvalidInput(
                    "batch output cell array must have bounded rectangular rows".into(),
                ));
            }
            SpreadsheetValue::Cells(
                rows.iter()
                    .map(|row| {
                        row.iter()
                            .map(|value| shared_batch_literal(value, limits, depth + 1, used))
                            .collect()
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        }
    })
}

/// Format one option with the shared bounded IO literal formatter. A raw blank cell remains inheritance.
fn format_batch_literal(value: &BatchOptionValue, limits: &LiteralLimits) -> Result<String> {
    if matches!(value, BatchOptionValue::Blank) {
        return Ok(String::new());
    }
    designopt_io::literals::format_spreadsheet_value(
        &shared_batch_literal(value, limits, 0, &mut 0)?,
        limits,
    )
}
/// Write literal batch configurations as native CSV or XLSX tables with exact `id` and `reference_id` columns.
/// Use the union of option names in sorted order. Missing options write blank inheritance cells.
/// XLSX uses `options.sheet` or `Batch`. Output limits are checked by the native IO writer.
/// A `.csv` table is always comma-separated. `options.delimiter` applies only to reading, so `Some` returns
/// `InvalidInput("delimiter applies only to reading batch tables; write_batch_cases writes comma-separated .csv
/// tables")`, and `validate` rejects a `csv.delimiter` other than the comma; neither creates a file.
/// DesignOptPy has no batch writer, so this is native behavior only.
pub fn write_batch_cases(
    path: impl AsRef<Path>,
    cases: &[BatchCase<BatchConfiguration>],
    options: &BatchTableOptions,
) -> Result<()> {
    options.validate()?;
    if options.delimiter.is_some() {
        return Err(DesignOptError::InvalidInput(
            "delimiter applies only to reading batch tables; \
             write_batch_cases writes comma-separated .csv tables"
                .into(),
        ));
    }
    validate_batch_cases(cases, |_| Ok(()))?;
    if cases.iter().any(|case| {
        case.id != case.id.trim()
            || case
                .reference_id
                .as_ref()
                .is_some_and(|reference| reference != reference.trim())
    }) {
        return Err(DesignOptError::InvalidInput(
            "batch table output requires trimmed identifiers".into(),
        ));
    }
    let names = cases
        .iter()
        .flat_map(|case| case.options.keys().cloned())
        .collect::<BTreeSet<_>>();
    if names
        .iter()
        .any(|name| name == "id" || name == "reference_id" || name.trim().is_empty())
    {
        return Err(DesignOptError::InvalidInput(
            "batch option names must be nonblank and distinct from id and reference_id".into(),
        ));
    }
    let mut rows = vec![vec!["id".to_owned(), "reference_id".to_owned()]];
    rows[0].extend(names.iter().cloned());
    for case in cases {
        let mut row = vec![
            case.id.clone(),
            case.reference_id.clone().unwrap_or_default(),
        ];
        for name in &names {
            let text = case
                .options
                .get(name)
                .map(|value| format_batch_literal(value, &options.literals))
                .transpose()?
                .unwrap_or_default();
            // Check each encoded literal before opening a destination.
            let _ = parse_batch_option(&text, options)?;
            row.push(text);
        }
        rows.push(row);
    }
    let path = path.as_ref();
    match path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "csv" => {
            let mut bytes = Vec::new();
            write_csv(
                &mut bytes,
                &rows,
                &CsvOptions {
                    delimiter: b',',
                    rectangular: true,
                    ..options.csv.clone()
                },
            )?;
            std::fs::write(path, bytes)
                .map_err(|error| DesignOptError::Io(format!("write batch CSV: {error}")))
        }
        "xlsx" => write_xlsx(
            path,
            &WorkbookData {
                sheets: vec![Sheet {
                    name: options.sheet.clone().unwrap_or_else(|| "Batch".into()),
                    rows: rows
                        .into_iter()
                        .map(|row| row.into_iter().map(CellValue::Text).collect())
                        .collect(),
                }],
            },
            &options.workbook,
        ),
        _ => Err(DesignOptError::InvalidInput(
            "batch output requires CSV or XLSX".into(),
        )),
    }
}

/// Validate all case identifiers and option records before any model work.
/// `validate_options` receives each effective options record. Empty batches are valid.
pub fn validate_batch_cases<O>(
    cases: &[BatchCase<O>],
    mut validate_options: impl FnMut(&O) -> Result<()>,
) -> Result<()> {
    // Identifiers compare exactly, so `A` and `a` are two cases.
    let mut identifiers = BTreeSet::new();
    for case in cases {
        if case.id.trim().is_empty() || !identifiers.insert(case.id.as_str()) {
            return Err(DesignOptError::InvalidInput(
                "batch case IDs must be nonblank and exactly unique".into(),
            ));
        }
        validate_options(&case.options).map_err(|error| annotate_case(error, &case.id))?;
    }
    for case in cases {
        if case
            .reference_id
            .as_ref()
            .is_some_and(|reference| !identifiers.contains(reference.as_str()))
        {
            return Err(DesignOptError::InvalidInput(format!(
                "batch case '{}' references an unknown case",
                case.id
            )));
        }
    }
    Ok(())
}

/// Keep an error's category while adding its source case identifier to its message.
fn annotate_case(error: DesignOptError, case_id: &str) -> DesignOptError {
    let prefix = format!("batch case '{case_id}': ");
    match error {
        DesignOptError::InvalidInput(message) => DesignOptError::InvalidInput(prefix + &message),
        DesignOptError::Numerical(message) => DesignOptError::Numerical(prefix + &message),
        DesignOptError::Evaluation(message) => DesignOptError::Evaluation(prefix + &message),
        DesignOptError::Io(message) => DesignOptError::Io(prefix + &message),
    }
}

/// One completed runner result, paired with a copy of its source case.
#[derive(Debug, Clone, Serialize)]
pub struct BatchRun<O, T> {
    /// Effective options and identifiers used for this run.
    pub case: BatchCase<O>,
    /// Completed runner output.
    pub result: T,
}

/// A case failure with its original numerical error retained as a typed source.
#[derive(Debug)]
pub struct BatchFailure {
    /// Failed case identifier.
    pub case_id: String,
    /// Original error category and diagnostic message.
    pub source: DesignOptError,
}

impl fmt::Display for BatchFailure {
    /// Format the failed case identifier and its original error without changing its category.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "batch case '{}': {}", self.case_id, self.source)
    }
}

impl std::error::Error for BatchFailure {
    /// Expose the underlying `DesignOptError` for typed downstream diagnostics.
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Streaming generic batch runner. It stores no completed results.
/// The first runner failure ends the stream after returning that case's typed error.
pub struct BatchIter<'a, O, T, R, F> {
    cases: std::slice::Iter<'a, BatchCase<O>>,
    baseline: R,
    runner: F,
    failed: bool,
    output: PhantomData<T>,
}

/// Create a streaming batch after validating all IDs and options.
/// The runner receives each case and a mutable clone of `baseline`.
/// Generator clones must copy independent state. Under this contract, the caller's generator never advances.
/// The runner can capture an evaluator or create one per case.
pub fn iter_batch<'a, O: Clone, T, R: Rng + Clone, F>(
    cases: &'a [BatchCase<O>],
    baseline: &R,
    validate_options: impl FnMut(&O) -> Result<()>,
    runner: F,
) -> Result<BatchIter<'a, O, T, R, F>>
where
    F: FnMut(&BatchCase<O>, &mut R) -> Result<T>,
{
    validate_batch_cases(cases, validate_options)?;
    Ok(BatchIter {
        cases: cases.iter(),
        baseline: baseline.clone(),
        runner,
        failed: false,
        output: PhantomData,
    })
}

impl<O: Clone, T, R: Rng + Clone, F> Iterator for BatchIter<'_, O, T, R, F>
where
    F: FnMut(&BatchCase<O>, &mut R) -> Result<T>,
{
    type Item = std::result::Result<BatchRun<O, T>, BatchFailure>;

    /// Execute one case from the common starting generator state.
    /// Return its complete output or a typed failure. Do not accumulate previous outputs.
    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let case = self.cases.next()?;
        let run = run_case(case, &self.baseline, |case, rng| (self.runner)(case, rng));
        self.failed = run.is_err();
        Some(run)
    }
}

/// Run one case from a fresh clone of the common generator start.
///
/// Inputs: the case, the common generator start `baseline`, and the `runner` of the case.
/// Output: the completed record with a copy of the case, or the runner error with the case identifier.
/// The clone gives every case the same first draws, so the cases use common random numbers.
fn run_case<O: Clone, T, R: Clone>(
    case: &BatchCase<O>,
    baseline: &R,
    runner: impl FnOnce(&BatchCase<O>, &mut R) -> Result<T>,
) -> std::result::Result<BatchRun<O, T>, BatchFailure> {
    let mut rng = baseline.clone();
    match runner(case, &mut rng) {
        Ok(result) => Ok(BatchRun {
            case: case.clone(),
            result,
        }),
        Err(source) => Err(BatchFailure {
            case_id: case.id.clone(),
            source,
        }),
    }
}

/// Collect the generic batch stream. All case options are checked before the first runner call.
/// Return completed records in input order, or the first typed case failure.
pub fn run_batch<O: Clone, T, R: Rng + Clone>(
    cases: &[BatchCase<O>],
    baseline: &R,
    validate_options: impl FnMut(&O) -> Result<()>,
    runner: impl FnMut(&BatchCase<O>, &mut R) -> Result<T>,
) -> std::result::Result<Vec<BatchRun<O, T>>, BatchFailure> {
    let stream =
        iter_batch(cases, baseline, validate_options, runner).map_err(|source| BatchFailure {
            case_id: "<validation>".into(),
            source,
        })?;
    stream.collect()
}

/// Collect a generic batch on up to `workers` threads, with the same answer as `run_batch`.
///
/// Inputs: `cases`, `baseline`, and `validate_options` as for `run_batch`; `workers`, the largest number
/// of threads (default choice `WorkerCount::ONE`); and a `runner` that threads can share (`Fn + Sync`).
/// Output: the completed records in input order, or the first case failure in input order.
/// A validation error uses the case identifier `<validation>`, as in `run_batch`.
///
/// With one worker, the cases run on the calling thread in input order, and the batch stops at the
/// first failure, exactly as `run_batch` does. With more workers, several cases run at the same time.
///
/// Theory: each case starts from its own clone of `baseline` and reads no output of another case.
/// The cases are therefore independent, and the order in which threads finish them changes no record.
/// A runner that keeps state between cases breaks this independence, for example a shared counter.
/// After a failure, cases above the failed case can also have run; their outputs are dropped.
/// Elapsed times can change, because the threads compete for processors.
pub fn run_batch_parallel<O, T, R>(
    cases: &[BatchCase<O>],
    baseline: &R,
    validate_options: impl FnMut(&O) -> Result<()>,
    workers: WorkerCount,
    runner: impl Fn(&BatchCase<O>, &mut R) -> Result<T> + Sync,
) -> std::result::Result<Vec<BatchRun<O, T>>, BatchFailure>
where
    O: Clone + Send + Sync,
    T: Send,
    R: Rng + Clone + Sync,
{
    validate_batch_cases(cases, validate_options).map_err(|source| BatchFailure {
        case_id: "<validation>".into(),
        source,
    })?;
    // Each case clones the common start and reads no other case, so the cases are independent.
    try_map_ordered(workers, cases, |_, case| run_case(case, baseline, &runner))
}

/// One retained iteration's scientific summary. Counts describe evaluated samples only.
///
/// Normalized measures divide by the configured measure of the domain, so the units of one measure function cancel.
/// A change ratio divides by the previous iteration. The first iteration has a zero predecessor. A ratio is NaN
/// (undefined) when the predecessor is zero, NaN, or infinite, or when the quotient is not finite, so the first
/// ratio is always NaN, as in DesignOptPy. NaN never reads as a measured growth.
#[derive(Debug, Clone, Serialize)]
pub struct BoxIterationMetrics {
    /// Exploration or consolidation phase.
    pub phase: OptimizationPhase,
    /// One-based iteration within the phase.
    pub iteration: usize,
    /// Evaluated rows in this iteration.
    pub evaluations: usize,
    /// Actual cumulative rows through this retained record.
    pub cumulative_evaluations: usize,
    /// Acceptable count divided by evaluated count, measured before trimming.
    pub purity_before_trim: f64,
    /// Rows that meet all performance requirements.
    pub good_count: usize,
    /// Rows that meet all physical feasibility requirements.
    pub physically_feasible_count: usize,
    /// Acceptable rows.
    pub acceptable_count: usize,
    /// Useful rows.
    pub useful_count: usize,
    /// Jointly acceptable and useful count before trimming.
    pub joint_count: usize,
    /// Exploration growth rate. None during consolidation.
    pub growth_rate: Option<f64>,
    /// Configured measure before trimming.
    pub measure_before_trim: f64,
    /// Configured measure after trimming.
    pub measure_after_trim: f64,
    /// Pre-trim measure divided by the domain measure. None when the domain measure is unavailable or zero.
    pub normalized_measure_before_trim: Option<f64>,
    /// Post-trim measure divided by the domain measure. None when the domain measure is unavailable or zero.
    pub normalized_measure_after_trim: Option<f64>,
    /// Change ratio of the pre-trim measure. NaN when undefined (see the type documentation).
    pub ratio_measure_change_before_trim: f64,
    /// Change ratio of the post-trim measure. NaN when undefined (see the type documentation).
    pub ratio_measure_change_after_trim: f64,
    /// Candidate-box side lengths before trimming, one per design variable.
    pub interval_size_before_trim: Vec<f64>,
    /// Candidate-box side lengths after trimming, one per design variable.
    pub interval_size_after_trim: Vec<f64>,
    /// Pre-trim side lengths divided by the domain side lengths. A fixed domain coordinate gives NaN.
    pub normalized_interval_size_before_trim: Vec<f64>,
    /// Post-trim side lengths divided by the domain side lengths. A fixed domain coordinate gives NaN.
    pub normalized_interval_size_after_trim: Vec<f64>,
    /// Change ratio of each pre-trim side length. NaN where undefined.
    pub ratio_interval_size_change_before_trim: Vec<f64>,
    /// Change ratio of each post-trim side length. NaN where undefined.
    pub ratio_interval_size_change_after_trim: Vec<f64>,
    /// Stage durations of this iteration in seconds.
    pub timings: crate::IterationTimings,
    /// Cumulative recorded iteration wall time in seconds.
    pub cumulative_seconds: f64,
    /// A rollback leaves the previous candidate unchanged.
    pub rolled_back: bool,
}

/// Return one change ratio `current / previous`, or NaN when it is undefined.
///
/// Inputs: the value of this iteration and the value of the previous one; `None` marks the first iteration, whose
/// predecessor is zero. Output: the quotient, or NaN when the predecessor is zero, NaN, or infinite, or when the quotient
/// is not finite. The ratio describes relative growth, and a growth from zero or from an undefined value has no finite
/// ratio. An infinite ratio would read as a measured, unbounded growth in ratio plots, so NaN marks it undefined.
/// DesignOptPy uses the same rule.
fn change_ratio(current: f64, previous: Option<f64>) -> f64 {
    let previous = previous.unwrap_or(0.0);
    let ratio = current / previous;
    if previous == 0.0 || !previous.is_finite() || !ratio.is_finite() {
        f64::NAN
    } else {
        ratio
    }
}

/// Return the change ratio of an optional component metric, or `None` when it is undefined.
///
/// Inputs: the value of this iteration and the value of the previous one, each `None` when unavailable; the first
/// iteration passes `None`, because its predecessor is zero. Output: `None` for an unavailable value or predecessor,
/// and wherever `change_ratio` gives NaN; otherwise the finite quotient. Box metrics give NaN in the same cases.
fn optional_change_ratio(current: Option<f64>, previous: Option<f64>) -> Option<f64> {
    let ratio = change_ratio(current?, previous);
    (!ratio.is_nan()).then_some(ratio)
}

/// Return one change ratio per entry of an aligned vector.
fn change_ratios(current: &[f64], previous: Option<&[f64]>) -> Vec<f64> {
    current
        .iter()
        .enumerate()
        .map(|(i, value)| change_ratio(*value, previous.map(|row| row[i])))
        .collect()
}

/// Return a volume for a summary, or None when it overflows or a positive volume underflows.
/// A summary failure keeps the completed run, so the metric is unavailable instead.
fn available_volume(bounds: &DesignBox) -> Option<f64> {
    let volume = bounds.volume();
    let underflow = volume == 0.0 && bounds.lengths().iter().all(|width| *width > 0.0);
    (volume.is_finite() && !underflow).then_some(volume)
}

/// Divide a value by an available positive scale, or return None.
fn normalized(value: f64, scale: Option<f64>) -> Option<f64> {
    scale
        .filter(|scale| *scale > 0.0)
        .map(|scale| value / scale)
        .filter(|ratio| ratio.is_finite())
}

/// Return the zero-based first and last positions of one phase in an ordered history.
fn phase_span(
    phases: impl Iterator<Item = OptimizationPhase> + Clone,
    phase: OptimizationPhase,
) -> Option<(usize, usize)> {
    let first = phases.clone().position(|value| value == phase)?;
    let count = phases.filter(|value| *value == phase).count();
    Some((first, first + count - 1))
}

/// Box run summary. Scalar totals remain available when iteration history was disabled.
#[derive(Debug, Clone, Serialize)]
pub struct BoxRunMetrics {
    /// Actual completed iterations, independent of retained history.
    pub iterations: usize,
    /// Actual evaluated model rows.
    pub evaluated_rows: usize,
    /// Actual evaluator calls.
    pub evaluation_batches: usize,
    /// Optimizer's own termination reason.
    pub termination_reason: SsoTerminationReason,
    /// Ordered phase and operation stop evidence from the optimizer.
    pub termination_reasons: Vec<SsoTerminationReason>,
    /// Whether any useful evaluated rows support the returned candidate.
    pub has_useful_retained_evidence: bool,
    /// Final configured measure, supplied by the optimizer.
    pub final_measure: f64,
    /// Configured measure of the domain. None when it is not finite.
    pub domain_measure: Option<f64>,
    /// Final ambient box volume. Finite zero can describe fixed coordinates. None when the volume is not representable.
    pub final_box_volume: Option<f64>,
    /// Final volume divided by domain volume; unavailable for a zero-volume domain or an unavailable volume.
    pub normalized_box_volume: Option<f64>,
    /// Whether any retained iteration held a design that is not useful, so requirement spaces are relevant.
    pub is_using_requirement_spaces: bool,
    /// Zero-based first and last retained positions of exploration. None when the phase is absent.
    pub exploration_span: Option<(usize, usize)>,
    /// Zero-based first and last retained positions of consolidation. None when the phase is absent.
    pub consolidation_span: Option<(usize, usize)>,
    /// Full run wall time in seconds.
    pub elapsed_seconds: f64,
    /// Aligned retained iteration metrics. `None` means that history was disabled.
    pub history: Option<Vec<BoxIterationMetrics>>,
}

/// Convert a native box result into truthful scalar totals and optional iteration summaries.
/// Preserve sampled pre-trim purity as pre-trim evidence. It is not a final-region certificate.
/// A non-finite box or domain measure keeps the completed run, and the matching metric is `None`.
pub fn postprocess_box(result: &BoxOptimizationResult) -> Result<BoxRunMetrics> {
    let volume = available_volume(&result.candidate_box);
    let domain_volume = available_volume(&result.design_space);
    let domain_widths = result.design_space.lengths();
    let relative = |sizes: &Array1<f64>| -> Vec<f64> {
        sizes
            .iter()
            .zip(&domain_widths)
            .map(|(size, width)| size / width)
            .collect()
    };
    let history = if result.options.retain_history {
        let mut evaluations = 0_usize;
        let mut seconds = 0.0;
        let mut metrics: Vec<BoxIterationMetrics> = Vec::new();
        for record in &result.iterations {
            evaluations = evaluations
                .checked_add(record.number_samples)
                .ok_or_else(|| {
                    DesignOptError::Numerical("batch evaluation total overflow".into())
                })?;
            seconds += record.timings.total;
            let before = record.interval_size_before_trim.to_vec();
            let after = record.interval_size_after_trim.to_vec();
            let previous = metrics.last();
            metrics.push(BoxIterationMetrics {
                phase: record.phase,
                iteration: record.iteration,
                evaluations: record.number_samples,
                cumulative_evaluations: evaluations,
                purity_before_trim: record.purity,
                good_count: record.number_good,
                physically_feasible_count: record.number_physically_feasible,
                acceptable_count: record.number_acceptable,
                useful_count: record.number_useful,
                joint_count: record.number_joint,
                growth_rate: record.growth_rate,
                measure_before_trim: record.measure_before,
                measure_after_trim: record.measure_after,
                normalized_measure_before_trim: normalized(
                    record.measure_before,
                    result.domain_measure,
                ),
                normalized_measure_after_trim: normalized(
                    record.measure_after,
                    result.domain_measure,
                ),
                ratio_measure_change_before_trim: change_ratio(
                    record.measure_before,
                    previous.map(|row| row.measure_before_trim),
                ),
                ratio_measure_change_after_trim: change_ratio(
                    record.measure_after,
                    previous.map(|row| row.measure_after_trim),
                ),
                normalized_interval_size_before_trim: relative(&record.interval_size_before_trim),
                normalized_interval_size_after_trim: relative(&record.interval_size_after_trim),
                ratio_interval_size_change_before_trim: change_ratios(
                    &before,
                    previous.map(|row| row.interval_size_before_trim.as_slice()),
                ),
                ratio_interval_size_change_after_trim: change_ratios(
                    &after,
                    previous.map(|row| row.interval_size_after_trim.as_slice()),
                ),
                interval_size_before_trim: before,
                interval_size_after_trim: after,
                timings: record.timings.clone(),
                cumulative_seconds: seconds,
                rolled_back: record.rolled_back,
            });
        }
        Some(metrics)
    } else {
        None
    };
    Ok(BoxRunMetrics {
        iterations: result.n_iterations,
        evaluated_rows: result.evaluated_rows,
        evaluation_batches: result.evaluation_batches,
        termination_reason: result.termination_reason,
        termination_reasons: result.termination_reasons.clone(),
        has_useful_retained_evidence: result.has_useful_retained_evidence,
        final_measure: result.final_measure,
        domain_measure: result.domain_measure,
        final_box_volume: volume,
        normalized_box_volume: volume.and_then(|value| normalized(value, domain_volume)),
        is_using_requirement_spaces: result
            .iterations
            .iter()
            .any(|record| record.number_useful != record.number_samples),
        exploration_span: phase_span(
            result.iterations.iter().map(|record| record.phase),
            OptimizationPhase::Exploration,
        ),
        consolidation_span: phase_span(
            result.iterations.iter().map(|record| record.phase),
            OptimizationPhase::Consolidation,
        ),
        elapsed_seconds: result.elapsed_seconds,
        history,
    })
}

/// Streamed batch runs, together with what the common case limits changed before the first run.
/// `limit_diagnostics` holds the cases that the limits changed and the cases that the limits made equal.
/// Two equalized cases execute equal settings, so their comparison says nothing about the declared difference.
/// Iterate this value to run the cases one by one.
pub struct BatchRuns<I> {
    /// Cases that the limits changed, and declared cases that the limits made equal.
    pub limit_diagnostics: BatchCaseLimitDiagnostics,
    /// The case stream. It stops after the first failure.
    pub runs: I,
}

impl<I: Iterator> Iterator for BatchRuns<I> {
    type Item = I::Item;

    /// Run the next case and return its result, or `None` after the last case or the first failure.
    fn next(&mut self) -> Option<Self::Item> {
        self.runs.next()
    }
}

/// Completed batch runs of a collecting runner, together with what the common case limits changed.
/// `limit_diagnostics` has the meaning of `BatchRuns::limit_diagnostics`.
#[derive(Debug)]
pub struct CollectedBatchRuns<T> {
    /// Cases that the limits changed, and declared cases that the limits made equal.
    pub limit_diagnostics: BatchCaseLimitDiagnostics,
    /// Every completed run in case order, or the first case failure in case order.
    pub runs: std::result::Result<Vec<T>, BatchFailure>,
}

/// Final box and metrics, with an optional complete optimization trace.
#[derive(Debug, Clone, Serialize)]
pub struct BatchBoxRun {
    /// Final candidate geometry, preserved even when the full trace is discarded.
    pub solution_space: DesignBox,
    /// Scientific summary computed before optional trace removal.
    pub metrics: BoxRunMetrics,
    /// Full result, or `None` when metrics-only retention was requested.
    pub optimization_result: Option<BoxOptimizationResult>,
    /// Actual resolved options, retained also when the complete trace is released.
    pub executed_options: BoxSsoOptions,
}

/// Stream native box SSO cases with matched generator starts and a shared mutable evaluator.
/// Validate every options record and the common initial box before any model evaluation.
/// `retain_optimization_results=false` changes retention only. It does not change search work or options.
/// Use generic `iter_batch` to create isolated evaluators or run component SSO cases.
/// Use `run_batch_box_parallel` to run the cases on several threads with one evaluator per case.
/// The returned value iterates the runs and holds the limit diagnostics.
/// The generator type must own its state (`'static`), because each run records a `ChaCha8Rng` start state.
pub fn iter_batch_box<'a, E: DesignEvaluator + ?Sized, R: Rng + Clone + 'static>(
    cases: &[BatchCase<BoxSsoOptions>],
    evaluator: &'a mut E,
    initial: &'a DesignBox,
    domain: &'a DesignBox,
    baseline: &R,
    retain_optimization_results: bool,
    case_limits: Option<&BatchCaseLimits>,
) -> Result<
    BatchRuns<
        impl Iterator<Item = std::result::Result<BatchRun<BoxSsoOptions, BatchBoxRun>, BatchFailure>>
        + 'a,
    >,
> {
    validate_batch_box(initial, domain)?;
    let prepared = prepare_box_case_limits(cases, case_limits)?;
    let limit_diagnostics = prepared.diagnostics;
    let declared = cases.to_vec();
    let baseline = baseline.clone();
    let runs = declared.into_iter().zip(prepared.executed_options).scan(
        false,
        move |failed, (case, executed_options)| {
            if *failed {
                return None;
            }
            let result = run_box_case(
                evaluator,
                initial,
                domain,
                executed_options,
                &baseline,
                retain_optimization_results,
            );
            Some(match result {
                Ok(result) => Ok(BatchRun { case, result }),
                Err(source) => {
                    *failed = true;
                    Err(BatchFailure {
                        case_id: case.id,
                        source,
                    })
                }
            })
        },
    );
    Ok(BatchRuns {
        limit_diagnostics,
        runs,
    })
}

/// Require a batch initial box inside its domain, with the same dimension.
fn validate_batch_box(initial: &DesignBox, domain: &DesignBox) -> Result<()> {
    if initial.dimension() != domain.dimension()
        || initial
            .lower()
            .iter()
            .zip(domain.lower())
            .any(|(a, b)| a < b)
        || initial
            .upper()
            .iter()
            .zip(domain.upper())
            .any(|(a, b)| a > b)
    {
        return Err(DesignOptError::InvalidInput(
            "batch initial box must lie inside its same-dimensional domain".into(),
        ));
    }
    Ok(())
}

/// Run one box SSO case from a fresh clone of `baseline` and summarize it.
///
/// Inputs: the case evaluator, the common initial box and domain, the executed options of the case,
/// the common generator start, and the retention choice. Output: the final box, the metrics, the
/// executed options, and the complete result when `retain_optimization_results` is true.
fn run_box_case<E: DesignEvaluator + ?Sized, R: Rng + Clone + 'static>(
    evaluator: &mut E,
    initial: &DesignBox,
    domain: &DesignBox,
    executed_options: BoxSsoOptions,
    baseline: &R,
    retain_optimization_results: bool,
) -> Result<BatchBoxRun> {
    let mut rng = baseline.clone();
    let result = optimize_box(evaluator, initial, domain, &executed_options, &mut rng)?;
    let metrics = postprocess_box(&result)?;
    Ok(BatchBoxRun {
        solution_space: result.candidate_box.clone(),
        metrics,
        optimization_result: retain_optimization_results.then_some(result),
        executed_options,
    })
}

/// Run native box SSO cases on up to `workers` threads, with one new evaluator for each case.
///
/// Inputs: as for `iter_batch_box`, except two. `evaluator` is a factory that threads can share; it
/// returns a new evaluator for each case. `workers` is the largest number of threads; the default
/// choice is `WorkerCount::ONE`. Output: the limit diagnostics, and the completed runs in case order or
/// the first case failure in case order. Every options record and the initial box are checked before
/// any model evaluation.
///
/// With one worker, the cases run on the calling thread in input order, and the batch stops at the
/// first failure. The runs then equal those of `iter_batch_box` when each new evaluator answers as the
/// shared evaluator of the stream does, that is, when the evaluator is deterministic and keeps no
/// state between cases. With more workers, several cases run at the same time.
///
/// Theory: each case owns its evaluator and its clone of `baseline`, so the cases share no mutable
/// state. The thread schedule therefore changes no box, metric, status, or counter. Elapsed times and
/// stage timings can change, because the threads compete for processors. An evaluator that keeps state
/// across cases, for example a compensation evaluator with `append_new_closest`, can give other
/// results here than in the stream, because each case starts with a new instance. After a failure,
/// cases above the failed case can also have run; their outputs are dropped. Memory holds the runs of
/// all cases at the same time.
#[allow(
    clippy::too_many_arguments,
    reason = "The stream inputs and the thread count are independent public controls."
)]
pub fn run_batch_box_parallel<E, R>(
    cases: &[BatchCase<BoxSsoOptions>],
    evaluator: impl Fn() -> E + Sync,
    initial: &DesignBox,
    domain: &DesignBox,
    baseline: &R,
    retain_optimization_results: bool,
    case_limits: Option<&BatchCaseLimits>,
    workers: WorkerCount,
) -> Result<CollectedBatchRuns<BatchRun<BoxSsoOptions, BatchBoxRun>>>
where
    E: DesignEvaluator,
    R: Rng + Clone + Sync + 'static,
{
    validate_batch_box(initial, domain)?;
    let prepared = prepare_box_case_limits(cases, case_limits)?;
    let work: Vec<_> = cases.iter().zip(prepared.executed_options).collect();
    // Each case owns its evaluator and its generator clone, so no case reads the state of another.
    let runs = try_map_ordered(workers, &work, |_, (case, executed_options)| {
        run_box_case(
            &mut evaluator(),
            initial,
            domain,
            executed_options.clone(),
            baseline,
            retain_optimization_results,
        )
        .map(|result| BatchRun {
            case: (*case).clone(),
            result,
        })
        .map_err(|source| BatchFailure {
            case_id: case.id.clone(),
            source,
        })
    });
    Ok(CollectedBatchRuns {
        limit_diagnostics: prepared.diagnostics,
        runs,
    })
}

/// Scientific summaries for one retained component iteration.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentIterationMetrics {
    /// Exploration or consolidation phase.
    pub phase: OptimizationPhase,
    /// One-based iteration number within the phase.
    pub iteration: usize,
    /// Model rows actually evaluated during this iteration.
    pub evaluations: usize,
    /// Actual cumulative rows through this retained record.
    pub cumulative_evaluations: usize,
    /// Sampled acceptable fraction before trimming.
    pub purity_before_trim: f64,
    /// Rows that meet all performance requirements.
    pub good_count: usize,
    /// Rows that meet all physical feasibility requirements.
    pub physically_feasible_count: usize,
    /// Acceptable rows.
    pub acceptable_count: usize,
    /// Useful rows.
    pub useful_count: usize,
    /// Jointly acceptable and useful rows.
    pub joint_count: usize,
    /// Exploration growth rate. None during consolidation.
    pub growth_rate: Option<f64>,
    /// Per-component pre-trim geometric measures with their original estimation uncertainty.
    pub measures_before: Vec<MeasureEstimate>,
    /// Per-component accepted post-trim measures with their original estimation uncertainty.
    pub measures_after: Vec<MeasureEstimate>,
    /// Product of the pre-trim component measures. None when a component measure is unavailable.
    pub measure_before_trim: Option<f64>,
    /// Product of the post-trim component measures. None when a component measure is unavailable.
    pub measure_after_trim: Option<f64>,
    /// Total pre-trim measure divided by the design-space volume. None when either is unavailable, or the volume is zero.
    pub normalized_measure_before_trim: Option<f64>,
    /// Total post-trim measure divided by the design-space volume. None when either is unavailable, or the volume is zero.
    pub normalized_measure_after_trim: Option<f64>,
    /// Change ratio of the total pre-trim measure. The first iteration has a zero predecessor. None when undefined:
    /// an unavailable measure, a zero or nonfinite predecessor (so always for the first iteration), or a nonfinite quotient.
    pub ratio_measure_change_before_trim: Option<f64>,
    /// Change ratio of the total post-trim measure, with the `None` rule of `ratio_measure_change_before_trim`.
    pub ratio_measure_change_after_trim: Option<f64>,
    /// Pre-trim component measures divided by the volume of the component domain.
    pub normalized_component_measure_before_trim: Vec<Option<f64>>,
    /// Post-trim component measures divided by the volume of the component domain.
    pub normalized_component_measure_after_trim: Vec<Option<f64>>,
    /// Change ratios of the pre-trim component measures, with the `None` rule of `ratio_measure_change_before_trim`.
    pub ratio_component_measure_change_before_trim: Vec<Option<f64>>,
    /// Change ratios of the post-trim component measures, with the `None` rule of `ratio_measure_change_before_trim`.
    pub ratio_component_measure_change_after_trim: Vec<Option<f64>>,
    /// Padding rows available after the padding limits.
    pub generated_padding: usize,
    /// Padding rows retained for this trim.
    pub used_padding: usize,
    /// Padding share of the evaluated and used rows. Zero when neither exists.
    pub padding_ratio: f64,
    /// Boundary-shape rows used by this trim.
    pub shape_samples: usize,
    /// Actual component-membership proposal rows used by the sampler.
    pub sampler_proposals: usize,
    /// Stage durations of this iteration in seconds, with the stage names of box records.
    pub timings: crate::IterationTimings,
    /// Recorded wall time in seconds.
    pub elapsed_seconds: f64,
    /// Cumulative recorded iteration wall time in seconds.
    pub cumulative_seconds: f64,
    /// Whether the iteration preserved its previous accepted regions after unsuitable samples.
    pub rolled_back: bool,
}

/// Component SSO summary with geometry availability and measurement uncertainty preserved.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentRunMetrics {
    /// Actual completed model iterations, independent of history retention.
    pub iterations: usize,
    /// Actual evaluated full-design rows.
    pub evaluated_rows: usize,
    /// Actual evaluator calls.
    pub evaluation_batches: usize,
    /// Actual component-membership proposal rows, including interrupted sampling.
    pub sampler_proposals: usize,
    /// Optimizer's logical termination signal.
    pub termination_reason: ComponentTerminationReason,
    /// Ordered phase and operation stop evidence from the optimizer.
    pub termination_reasons: Vec<ComponentTerminationReason>,
    /// Whether any useful evaluated rows support the returned candidate.
    pub has_useful_retained_evidence: bool,
    /// Optional unavailable-geometry status from the optimizer.
    pub geometry_status: Option<GeometryStatus>,
    /// Final product of component measures, possibly estimated. `None` means measurement was unavailable.
    pub final_measure: Option<f64>,
    /// Original per-component measures, exactness flags, and uncertainty diagnostics.
    pub final_component_measures: Vec<MeasureEstimate>,
    /// Whether any retained iteration held a design that is not useful, so requirement spaces are relevant.
    pub is_using_requirement_spaces: bool,
    /// Zero-based first and last retained positions of exploration. None when the phase is absent.
    pub exploration_span: Option<(usize, usize)>,
    /// Zero-based first and last retained positions of consolidation. None when the phase is absent.
    pub consolidation_span: Option<(usize, usize)>,
    /// Total elapsed run wall time in seconds.
    pub elapsed_seconds: f64,
    /// Optional retained iteration summaries. `None` means that iteration retention was disabled.
    pub history: Option<Vec<ComponentIterationMetrics>>,
}

/// Summarize a native component result without replacing estimated measures by exact-volume claims.
/// Scalar counts remain available without retained iterations. Preserve every final measurement diagnostic.
/// Preserve an unavailable final measure as `None`, together with the original termination and geometry status.
/// A non-finite final or domain measure keeps the completed run, and the matching metric is `None`.
pub fn postprocess_components(result: &ComponentOptimizationResult) -> Result<ComponentRunMetrics> {
    let full_volume = available_volume(&result.design_space);
    let component_volumes = (0..result.component_layout.n_components())
        .map(|component| {
            result
                .component_layout
                .project_box(&result.design_space, component)
                .map(|bounds| available_volume(&bounds))
        })
        .collect::<Result<Vec<_>>>()?;
    let total = |measures: &[MeasureEstimate]| crate::components::product_measure(measures).ok();
    let relative = |measures: &[MeasureEstimate]| -> Vec<Option<f64>> {
        measures
            .iter()
            .zip(&component_volumes)
            .map(|(measure, volume)| measure.value.and_then(|value| normalized(value, *volume)))
            .collect()
    };
    // An unavailable earlier measure and the zero predecessor of the first iteration both give `None`.
    let component_ratios = |measures: &[MeasureEstimate],
                            previous: Option<&Vec<MeasureEstimate>>|
     -> Vec<Option<f64>> {
        measures
            .iter()
            .enumerate()
            .map(|(i, measure)| {
                optional_change_ratio(measure.value, previous.and_then(|row| row[i].value))
            })
            .collect()
    };
    let history = result.options.retain_iterations.then(|| {
        let mut evaluations = 0_usize;
        let mut seconds = 0.0;
        let mut metrics: Vec<ComponentIterationMetrics> = Vec::new();
        for record in &result.iterations {
            evaluations += record.number_samples;
            seconds += record.timings.total;
            let before = total(&record.measures_before);
            let after = total(&record.measures_after);
            let earlier = metrics.last();
            let ratio = |value: Option<f64>, previous: Option<Option<f64>>| {
                optional_change_ratio(value, previous.flatten())
            };
            let denominator = record.number_samples + record.used_padding;
            metrics.push(ComponentIterationMetrics {
                phase: record.phase,
                iteration: record.iteration,
                evaluations: record.number_samples,
                cumulative_evaluations: evaluations,
                purity_before_trim: record.purity,
                good_count: record.number_good,
                physically_feasible_count: record.number_physically_feasible,
                acceptable_count: record.number_acceptable,
                useful_count: record.number_useful,
                joint_count: record.number_joint,
                growth_rate: record.growth_rate,
                measures_before: record.measures_before.clone(),
                measures_after: record.measures_after.clone(),
                measure_before_trim: before,
                measure_after_trim: after,
                normalized_measure_before_trim: before
                    .and_then(|value| normalized(value, full_volume)),
                normalized_measure_after_trim: after
                    .and_then(|value| normalized(value, full_volume)),
                ratio_measure_change_before_trim: ratio(
                    before,
                    earlier.map(|row| row.measure_before_trim),
                ),
                ratio_measure_change_after_trim: ratio(
                    after,
                    earlier.map(|row| row.measure_after_trim),
                ),
                normalized_component_measure_before_trim: relative(&record.measures_before),
                normalized_component_measure_after_trim: relative(&record.measures_after),
                ratio_component_measure_change_before_trim: component_ratios(
                    &record.measures_before,
                    earlier.map(|row| &row.measures_before),
                ),
                ratio_component_measure_change_after_trim: component_ratios(
                    &record.measures_after,
                    earlier.map(|row| &row.measures_after),
                ),
                generated_padding: record.generated_padding,
                used_padding: record.used_padding,
                padding_ratio: if denominator == 0 {
                    0.0
                } else {
                    record.used_padding as f64 / denominator as f64
                },
                shape_samples: record.shape_samples_count,
                sampler_proposals: record.sampler_proposals,
                timings: record.timings.clone(),
                elapsed_seconds: record.timings.total,
                cumulative_seconds: seconds,
                rolled_back: record.rolled_back,
            });
        }
        metrics
    });
    Ok(ComponentRunMetrics {
        iterations: result.n_iterations,
        evaluated_rows: result.evaluated_rows,
        evaluation_batches: result.evaluation_batches,
        sampler_proposals: result.sampler_proposals,
        termination_reason: result.termination_reason,
        termination_reasons: result.termination_reasons.clone(),
        has_useful_retained_evidence: result.has_useful_retained_evidence,
        geometry_status: result.geometry_status,
        final_measure: result
            .final_measure
            .filter(|value| value.is_finite() && *value >= 0.0),
        final_component_measures: result.final_component_measures.clone(),
        is_using_requirement_spaces: result
            .iterations
            .iter()
            .any(|record| record.number_useful != record.number_samples),
        exploration_span: phase_span(
            result.iterations.iter().map(|record| record.phase),
            OptimizationPhase::Exploration,
        ),
        consolidation_span: phase_span(
            result.iterations.iter().map(|record| record.phase),
            OptimizationPhase::Consolidation,
        ),
        elapsed_seconds: result.elapsed_seconds,
        history,
    })
}

/// Final native component regions and metrics, with optional complete optimization evidence.
#[derive(Debug, Clone, Serialize)]
pub struct BatchComponentRun {
    /// Final owned native regions.
    pub solution_space: Vec<Region>,
    /// Scientific summaries retaining exactness and measurement uncertainty.
    pub metrics: ComponentRunMetrics,
    /// Full result, or `None` for explicit metrics-only retention.
    pub optimization_result: Option<ComponentOptimizationResult>,
    /// Actual resolved options, retained also when the complete trace is released.
    pub executed_options: ComponentSsoOptions,
}

impl BatchComponentRun {
    /// Export the retained frozen solution as data-only region metadata.
    /// Registry dependencies remain in each dynamic region descriptor. They do not promise executable or portable restoration.
    pub fn solution_metadata(&self) -> Result<serde_json::Value> {
        component_solution_metadata(&self.solution_space)
    }
}

/// Export frozen component regions as metadata, without serializing providers or inventing a restore operation.
/// Dynamic descriptors preserve their metadata-only or registry-dependent restoration declarations.
/// The returned object holds data only, so it contains no executable code and promises no portable restoration.
pub fn component_solution_metadata(regions: &[Region]) -> Result<serde_json::Value> {
    let regions = serde_json::to_value(regions).map_err(|error| {
        DesignOptError::Io(format!("serialize component region metadata: {error}"))
    })?;
    Ok(serde_json::json!({ "regions": regions }))
}

/// Stream component SSO cases with matched generator starts and fully typed options.
/// Validate all case options before model work. The component optimizer validates common geometry before its first sample.
/// Metrics-only retention changes stored evidence only. It preserves actual search settings and measurement diagnostics.
/// Use `run_batch_components_parallel` to run metrics-only cases of native regions on several threads.
/// The generator type must own its state (`'static`), because each run records a `ChaCha8Rng` start state.
#[allow(
    clippy::too_many_arguments,
    reason = "Cases, evaluator, geometry, generator, retention, and case limits are independent public controls."
)]
pub fn iter_batch_components<'a, E: DesignEvaluator, R: Rng + Clone + 'static>(
    cases: &[BatchCase<ComponentSsoOptions>],
    evaluator: &'a mut E,
    initial_regions: &'a [Region],
    domain: &'a DesignBox,
    layout: &'a ComponentLayout,
    baseline: &R,
    retain_optimization_results: bool,
    case_limits: Option<&BatchCaseLimits>,
) -> Result<
    BatchRuns<
        impl Iterator<
            Item = std::result::Result<
                BatchRun<ComponentSsoOptions, BatchComponentRun>,
                BatchFailure,
            >,
        > + 'a,
    >,
> {
    let prepared = prepare_component_case_limits(cases, case_limits)?;
    let limit_diagnostics = prepared.diagnostics;
    let declared = cases.to_vec();
    let baseline = baseline.clone();
    let runs = declared.into_iter().zip(prepared.executed_options).scan(
        false,
        move |failed, (case, executed_options)| {
            if *failed {
                return None;
            }
            let result = run_component_case(
                evaluator,
                initial_regions,
                domain,
                layout,
                executed_options,
                &baseline,
                retain_optimization_results,
            );
            Some(match result {
                Ok(result) => Ok(BatchRun { case, result }),
                Err(source) => {
                    *failed = true;
                    Err(BatchFailure {
                        case_id: case.id,
                        source,
                    })
                }
            })
        },
    );
    Ok(BatchRuns {
        limit_diagnostics,
        runs,
    })
}

/// Run one component SSO case from a fresh clone of `baseline` and summarize it.
///
/// Inputs: the case evaluator, the common initial regions, domain, and layout, the executed options of
/// the case, the common generator start, and the retention choice. Output: the final regions, the
/// metrics, the executed options, and the complete result when `retain_optimization_results` is true.
#[allow(
    clippy::too_many_arguments,
    reason = "The case evaluator, geometry, options, generator, and retention are independent inputs."
)]
fn run_component_case<E: DesignEvaluator, R: Rng + Clone + 'static>(
    evaluator: &mut E,
    initial_regions: &[Region],
    domain: &DesignBox,
    layout: &ComponentLayout,
    executed_options: ComponentSsoOptions,
    baseline: &R,
    retain_optimization_results: bool,
) -> Result<BatchComponentRun> {
    let mut rng = baseline.clone();
    let result = optimize_components(
        evaluator,
        initial_regions,
        domain,
        layout,
        &executed_options,
        &mut rng,
    )?;
    let metrics = postprocess_components(&result)?;
    Ok(BatchComponentRun {
        solution_space: result.candidate_regions.clone(),
        metrics,
        optimization_result: retain_optimization_results.then_some(result),
        executed_options,
    })
}

/// A native region of the parallel component batch.
///
/// A dynamic region can hold provider callbacks that run only on their owner thread, so the parallel
/// batch accepts only the four native variants. They hold owned data and single-thread caches, so they
/// can move between threads. They cannot be shared between threads (they are not `Sync`), because
/// their caches are `RefCell` values.
#[derive(Clone)]
enum NativeRegion {
    BoundingBox(BoundingBoxRegion),
    ConvexHull(ConvexHullRegion),
    Planar(PlanarRegion),
    CornerRemoval(CornerRemovalRegion),
}

impl NativeRegion {
    /// Return the native region, or `None` for a dynamic region.
    fn from_region(region: Region) -> Option<Self> {
        match region {
            Region::BoundingBox(region) => Some(Self::BoundingBox(region)),
            Region::ConvexHull(region) => Some(Self::ConvexHull(region)),
            Region::Planar(region) => Some(Self::Planar(region)),
            Region::CornerRemoval(region) => Some(Self::CornerRemoval(region)),
            Region::Dynamic(_) => None,
        }
    }

    /// Return the same region as a `Region` value.
    fn into_region(self) -> Region {
        match self {
            Self::BoundingBox(region) => Region::BoundingBox(region),
            Self::ConvexHull(region) => Region::ConvexHull(region),
            Self::Planar(region) => Region::Planar(region),
            Self::CornerRemoval(region) => Region::CornerRemoval(region),
        }
    }
}

/// The parts of a metrics-only component run that can move between threads.
struct TransferableComponentRun {
    solution_space: Vec<NativeRegion>,
    metrics: ComponentRunMetrics,
    executed_options: ComponentSsoOptions,
}

/// Run native component SSO cases on up to `workers` threads, with one new evaluator for each case.
///
/// Inputs: as for `iter_batch_components`, except three. `evaluator` is a factory that threads can
/// share; it returns a new evaluator for each case. `workers` is the largest number of threads; the
/// default choice is `WorkerCount::ONE`. There is no retention choice: every run is metrics-only, as
/// `retain_optimization_results = false` gives in the stream. Output: the limit diagnostics, and the
/// completed runs in case order or the first case failure in case order. Each run holds the final
/// regions, the metrics, and the executed options; `optimization_result` is always `None`.
/// Every options record is checked before any model evaluation.
///
/// Errors: a dynamic initial region is an input error, because its provider can hold callbacks that
/// run only on their owner thread. Use `iter_batch_components` for dynamic regions and for complete results.
///
/// With one worker, the cases run on the calling thread in input order, and the batch stops at the
/// first failure. The runs then equal the metrics-only runs of `iter_batch_components` when each new
/// evaluator answers as the shared evaluator of the stream does, that is, when the evaluator is
/// deterministic and keeps no state between cases. With more workers, several cases run at the same time.
///
/// Theory: each case owns its evaluator, its clone of `baseline`, and its copy of the initial regions,
/// so the cases share no mutable state. The stream copies the initial regions at the start of each
/// case too, so the copies change no result. The thread schedule therefore changes no region, metric,
/// status, or counter. Elapsed times and stage timings can change, because the threads compete for
/// processors. This runner keeps the metrics only. Memory holds the runs of all cases at the same time.
#[allow(
    clippy::too_many_arguments,
    reason = "The stream inputs and the thread count are independent public controls."
)]
pub fn run_batch_components_parallel<E, R>(
    cases: &[BatchCase<ComponentSsoOptions>],
    evaluator: impl Fn() -> E + Sync,
    initial_regions: &[Region],
    domain: &DesignBox,
    layout: &ComponentLayout,
    baseline: &R,
    case_limits: Option<&BatchCaseLimits>,
    workers: WorkerCount,
) -> Result<CollectedBatchRuns<BatchRun<ComponentSsoOptions, BatchComponentRun>>>
where
    E: DesignEvaluator,
    R: Rng + Clone + Sync + 'static,
{
    let prepared = prepare_component_case_limits(cases, case_limits)?;
    let native = initial_regions
        .iter()
        .cloned()
        .map(NativeRegion::from_region)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "the parallel component batch needs native regions; dynamic regions hold single-thread provider handles, so use iter_batch_components".into(),
            )
        })?;
    // The threads take their region copies from behind a lock, because region caches cannot be shared.
    let initial = Mutex::new(native);
    let work: Vec<_> = cases.iter().zip(prepared.executed_options).collect();
    // Each case owns its evaluator, its generator clone, and its region copy, so no case reads another.
    let runs = try_map_ordered(workers, &work, |_, (case, executed_options)| {
        let regions: Vec<Region> = initial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .cloned()
            .map(NativeRegion::into_region)
            .collect();
        run_component_case(
            &mut evaluator(),
            &regions,
            domain,
            layout,
            executed_options.clone(),
            baseline,
            false,
        )
        .and_then(|run| {
            let solution_space = run
                .solution_space
                .into_iter()
                .map(NativeRegion::from_region)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| {
                    DesignOptError::Numerical(
                        "a component run of native regions returned a dynamic region".into(),
                    )
                })?;
            Ok(TransferableComponentRun {
                solution_space,
                metrics: run.metrics,
                executed_options: run.executed_options,
            })
        })
        .map_err(|source| BatchFailure {
            case_id: case.id.clone(),
            source,
        })
    });
    // Rebuild the `Region` values on the calling thread, in case order.
    let runs = runs.map(|runs| {
        runs.into_iter()
            .zip(cases)
            .map(|(run, case)| BatchRun {
                case: case.clone(),
                result: BatchComponentRun {
                    solution_space: run
                        .solution_space
                        .into_iter()
                        .map(NativeRegion::into_region)
                        .collect(),
                    metrics: run.metrics,
                    optimization_result: None,
                    executed_options: run.executed_options,
                },
            })
            .collect()
    });
    Ok(CollectedBatchRuns {
        limit_diagnostics: prepared.diagnostics,
        runs,
    })
}

/// Descriptive statistics of finite scalar observations. Missing observations are counted separately.
/// Sample variance uses n-1. A single observation has no estimated sample variance or standard error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DescriptiveStatistics {
    /// Number of available finite observations.
    pub count: usize,
    /// Number of explicitly unavailable observations.
    pub missing: usize,
    /// Arithmetic mean, unavailable when no observation exists.
    pub mean: Option<f64>,
    /// Unbiased sample variance, available from two observations.
    pub sample_variance: Option<f64>,
    /// Standard error, computed as `sqrt(sample_variance)/sqrt(count)`.
    pub standard_error: Option<f64>,
    /// Smallest observation.
    pub minimum: Option<f64>,
    /// Largest observation.
    pub maximum: Option<f64>,
}

/// Summarize finite optional observations using a centered, scaled online variance recurrence.
/// `None` is unavailable evidence. NaN and infinity are errors, not silently omitted observations.
/// Return unavailable estimates when the sample count cannot identify them.
/// Center at the first observation to preserve small spreads around large offsets.
/// Scale the central sum and divide before restoring its squared scale to avoid intermediate overflow.
/// Unrepresentable variance, including positive variance underflow, returns a numerical error.
pub fn descriptive_statistics(
    values: impl IntoIterator<Item = Option<f64>>,
) -> Result<DescriptiveStatistics> {
    let mut count = 0_usize;
    let mut missing = 0_usize;
    let mut origin = None;
    let mut centered_mean = 0.0;
    let mut moment_scale = 0.0;
    let mut scaled_m2 = 0.0;
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for value in values {
        let Some(value) = value else {
            missing = missing
                .checked_add(1)
                .ok_or_else(|| DesignOptError::Numerical("statistics count overflow".into()))?;
            continue;
        };
        if !value.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "statistical observations must be finite or unavailable".into(),
            ));
        }
        count = count
            .checked_add(1)
            .ok_or_else(|| DesignOptError::Numerical("statistics count overflow".into()))?;
        let centered = value - *origin.get_or_insert(value);
        let delta = centered - centered_mean;
        centered_mean += delta / count as f64;
        let remainder = centered - centered_mean;
        if !centered.is_finite()
            || !delta.is_finite()
            || !centered_mean.is_finite()
            || !remainder.is_finite()
        {
            return Err(DesignOptError::Numerical(
                "statistical centered differences exceed the floating-point range".into(),
            ));
        }
        // Welford adds delta * remainder to the central sum. Store that sum divided by a common squared scale.
        let update_scale = delta.abs().max(remainder.abs());
        if update_scale > moment_scale {
            let ratio = moment_scale / update_scale;
            scaled_m2 = (scaled_m2 * ratio) * ratio;
            moment_scale = update_scale;
        }
        if moment_scale > 0.0 {
            scaled_m2 += (delta / moment_scale) * (remainder / moment_scale);
        }
        minimum = minimum.min(value);
        maximum = maximum.max(value);
        if !scaled_m2.is_finite() {
            return Err(DesignOptError::Numerical(
                "statistical moments exceed the floating-point range".into(),
            ));
        }
    }
    let mean = origin.map(|first| first + centered_mean);
    let variance = (count >= 2).then(|| {
        // Normalize before restoring the squared scale. The unnormalized central sum need not fit in f64.
        (moment_scale * (scaled_m2 / (count - 1) as f64)) * moment_scale
    });
    if mean.is_some_and(|value| !value.is_finite())
        || variance.is_some_and(|value| {
            !value.is_finite() || value < 0.0 || (value == 0.0 && minimum != maximum)
        })
    {
        return Err(DesignOptError::Numerical(
            "statistical mean or sample variance is not representable without overflow or positive-variance underflow".into(),
        ));
    }
    Ok(DescriptiveStatistics {
        count,
        missing,
        mean,
        sample_variance: variance,
        standard_error: variance.map(|value| value.sqrt() / (count as f64).sqrt()),
        minimum: (count > 0).then_some(minimum),
        maximum: (count > 0).then_some(maximum),
    })
}

/// Summarize matched case-minus-reference differences without breaking their replicate pairing.
/// Each pair contains optional finite observations. A missing member makes that pair unavailable.
/// Pairing keeps the covariance reduction that common random numbers can give. The variance of a difference is
/// `var(a) + var(b) - 2 cov(a, b)`. It is smaller than the sum of the two variances only when the paired outcomes
/// have positive covariance. A shared random state does not guarantee this: outcomes that respond to the shared
/// draws in opposite directions have negative covariance, and their difference varies more than either outcome.
/// Matching a pair with the outcome of another replicate removes the covariance term.
pub fn paired_difference_statistics(
    pairs: impl IntoIterator<Item = (Option<f64>, Option<f64>)>,
) -> Result<DescriptiveStatistics> {
    let mut differences = Vec::new();
    for (case, reference) in pairs {
        if case
            .into_iter()
            .chain(reference)
            .any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "paired observations must be finite or unavailable".into(),
            ));
        }
        differences.push(case.zip(reference).map(|(a, b)| a - b));
    }
    descriptive_statistics(differences)
}
