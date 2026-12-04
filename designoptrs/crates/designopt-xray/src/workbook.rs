//! Read and write Box X-Ray workbooks: one [`XRayConfig`] as the sheets of an XLSX or ODS file.
//!
//! A workbook lets a person set up an X-Ray session in a spreadsheet program.
//! DesignOptPy reads and writes the same five shared sheets, so one workbook serves both implementations.
//! The file suffix selects the format: `.ods` in any letter case is an OpenDocument spreadsheet (ODS).
//! Every other path is an Office Open XML workbook (XLSX).
//! The reader of [`designopt_io::workbook`] bounds the file structure before it parses a value.
//!
//! # Sheets
//!
//! | Sheet | One row holds |
//! | --- | --- |
//! | `Design Variables` | A design variable: name, display name, description, unit, design space bounds, and solution box bounds. |
//! | `Constant Parameters` | A constant parameter: name, display name, description, unit, and value. |
//! | `Quantities of Interest` | A performance quantity: name, display name, description, unit, critical lower and upper values, violation text and color, and an optional `Active` flag. |
//! | `Desired Plots` | A pair of design variables to project, by name. |
//! | `Other Options` | An option: its name in the `Description` column and its value in the `Value` column. |
//! | `Stored Samples` (optional) | A stored observation: one column for each design variable, performance quantity, and physical quantity. |
//! | `Native Configuration` (optional) | The JSON record of the settings that the shared sheets cannot hold, such as the physical quantities and the deficit options. |
//!
//! A workbook with a `Stored Samples` sheet needs no registered model.
//! A shared setting always comes from the shared sheets: a blank cell gives its default,
//! even when the `Native Configuration` sheet holds another value.
//! The `Native Configuration` sheet supplies only the other settings.
//!
//! # Reading rules
//!
//! - Sheet names and `Stored Samples` column names are exact.
//!   Other column headings match after the reader keeps only ASCII letters and digits and ignores letter case.
//!   Extra columns and blank rows are ignored.
//! - The reader never evaluates formulas or Python literals.
//! - Number text in the numeric sheets is one number token after each comma becomes a period.
//!   A comma is therefore always a decimal separator. The text `nan` means that the value is not given.
//! - Other Options names are exact. An unknown or repeated name fails, even with a blank value.
//!   The values use the shared spreadsheet literal grammar of [`designopt_io::literals`],
//!   such as `'mass'`, `{'mass','cost'}`, or `{'trimming_slack',0.25;'maximum_trimming_passes',Inf}`.
//!   `physical_feasibility_columns` is one name or a one-row or one-column cell of names.
//!   `optimization_options` is a name-value cell whose names are the box batch-table columns of
//!   [`designopt_sso::batch`].
//! - A violation color is color text, such as `#ff0000` or `red`, or an RGB triple in `[0, 1]` in one row or one
//!   column, such as `[1 0 0]` or `[1;0;0]`. A quoted text, such as `'red'`, and a cell, such as `{1,0,0}`, fail.
//!   Color text, without its surrounding white space, takes the first of these rules that matches:
//!   1. Hexadecimal: an optional `#`, then a nonzero multiple of three hexadecimal digits in any letter case.
//!      Each channel takes one third of the digits, so `abc`, `#ff0000`, and `#123456789` are colors.
//!   2. Cycle: `C` and one or more ASCII digits `n` select color `n mod 10` of the default Matplotlib property
//!      cycle (`C0` is `#1f77b4`). Rule 1 comes first, so `C13` is the hexadecimal color `#cc1133`, and `C3`
//!      is a cycle color.
//!   3. `none` in any letter case fails, because it draws nothing.
//!   4. Name: a name of the Matplotlib color table, such as `red` or `tab:blue`. A text of more than one
//!      character also matches in lowercase. A one-character text must be one of the lowercase codes `b`, `c`,
//!      `g`, `k`, `m`, `r`, `w`, or `y`.
//!   5. `#rgba` or `#rrggbbaa`: the opacity digits are ignored.
//!   6. Gray level: a decimal number `v` in `[0, 1]` gives the gray `(v, v, v)`.
//!   7. Any other text fails.
//!
//!   A blank color cell uses the fill of its cell, because the fill is the author's data.
//!   An ODS cell gives the background color of its cell style chain, without theme or tint.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::digest::hexadecimal;
use crate::{
    ConfigurationSource, DesignParameter, DesignVariable, LegendStyleOptions, LineStyleCode,
    LineStyleOptions, MarkerCode, MarkerCriterion, MarkerStyleOptions, PaintColor,
    PatchStyleOptions, ProjectionView, QuantityOfInterest, Result, SourceWorkbook,
    TextStyleOptions, XRayConfig, XRayDisplayOptions, XRayError, XRayResourceLimits,
};
use designopt_core::{DesignBox, Sha256};
use designopt_io::literals::{
    LiteralLimits, SpreadsheetValue, format_spreadsheet_value, parse_spreadsheet_value,
};
use designopt_io::workbook::{
    CellValue, Sheet, WorkbookData, WorkbookLimits, read_workbook_with_cell_fills, write_xlsx,
};
use designopt_sso::batch::{
    BatchOptionValue, BatchTableOptions, name_value_configuration, parse_batch_option,
    prepare_box_options,
};
use designopt_sso::{BoxSsoOptions, RequirementSpace};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// Name of the sheet that holds stored observations.
const STORED_SAMPLES_SHEET: &str = "Stored Samples";
/// Name of the sheet that holds the performance quantities and their violation colors.
const QUANTITIES_SHEET: &str = "Quantities of Interest";

/// Other Options names that this reader implements, compared exactly. Any other name fails, even with a blank value.
/// The first 26 names belong to the shared sheets. `retain_raw_measures` exists only in DesignOptRs workbooks.
const OTHER_OPTION_NAMES: [&str; 27] = [
    "number_samples_per_plot",
    "monitor",
    "maximum_number_of_plots_per_row",
    "marker_colors_criterion",
    "initial_view",
    "reuse_transposed_pair_samples",
    "reuse_unchanged_projections",
    "batch_across_pairs",
    "physical_feasibility_columns",
    "optimization_options",
    "maximum_evaluation_batch_size",
    "sampling_options",
    "plot_options_valid",
    "plot_options_bad",
    "plot_options_physically_infeasible",
    "plot_options_intervals",
    "plot_options_box",
    "axis_labels_options",
    "legend_options",
    "draggable_lines_color",
    "draggable_line_options",
    "patch_relative_width",
    "patch_alpha",
    "patch_options",
    "physical_lower",
    "physical_upper",
    "retain_raw_measures",
];

/// The portable keys of the marker style rows (`Axes.scatter`), in the order of `MarkerStyleOptions`.
const MARKER_KEYS: [&str; 6] = [
    "marker",
    "s",
    "facecolors",
    "edgecolors",
    "linewidths",
    "alpha",
];
/// The portable keys of the line style rows (`Line2D`), in the order of `LineStyleOptions`.
const LINE_KEYS: [&str; 4] = ["color", "linewidth", "linestyle", "alpha"];
/// The portable keys of `axis_labels_options` (`Text`), in the order of `TextStyleOptions`.
const TEXT_KEYS: [&str; 2] = ["fontsize", "color"];
/// The portable key of `legend_options` (`Axes.legend`).
const LEGEND_KEYS: [&str; 1] = ["fontsize"];
/// The portable keys of `patch_options` (`Patch`), in the order of `PatchStyleOptions`.
const PATCH_KEYS: [&str; 3] = ["facecolor", "edgecolor", "linewidth"];

/// A workbook file as a [`ConfigurationSource`], read with [`read_xray_workbook`].
pub struct WorkbookSource {
    /// Path of the XLSX or ODS file.
    pub path: PathBuf,
    /// ID of the registered evaluator. Blank selects the `Stored Samples` sheet.
    pub evaluator_id: String,
    /// Version of the registered evaluator. Ignored for stored observations.
    pub evaluator_version: String,
    /// Structural bounds of the file read.
    pub workbook_limits: WorkbookLimits,
}

impl ConfigurationSource for WorkbookSource {
    /// Read and validate the configuration. The reader never imports or runs model code.
    fn read_configuration(&self, limits: &XRayResourceLimits) -> Result<XRayConfig> {
        read_xray_workbook(
            &self.path,
            &self.evaluator_id,
            &self.evaluator_version,
            limits,
            &self.workbook_limits,
        )
    }
}

/// Return whether the workbook has a `Stored Samples` sheet, so that it needs no registered model.
pub fn has_stored_samples(data: &WorkbookData) -> bool {
    data.sheets
        .iter()
        .any(|sheet| sheet.name == STORED_SAMPLES_SHEET)
}

/// Read an XLSX or ODS workbook and bind it to a registered evaluator or to its `Stored Samples` sheet.
///
/// The values follow the [module rules](self#reading-rules) and the defaults of [`configuration_from_workbook`].
/// A blank `evaluator_id` selects the stored observations. A blank violation color uses the fill of its cell, and
/// red when the cell has no fill. The result holds the file identity in [`XRayConfig::source_workbook`]. The digest
/// reads the file a second time, after the bounded read, so a rejected file costs no digest.
///
/// # Errors
///
/// - The errors of [`configuration_from_workbook_with_samples`], also when both an evaluator ID and a
///   `Stored Samples` sheet are present.
/// - [`XRayError::Core`] with the error of [`designopt_io::workbook::read_workbook_with_cell_fills`] when the
///   bounded read fails, for example when the file breaks a bound of `workbook_limits`.
/// - [`XRayError::Io`] when the second read cannot resolve, open, or read the file.
/// - [`XRayError::InvalidInput`] when the file grows beyond `workbook_limits.zip.max_file_bytes` between the two
///   reads. Other changes between the two reads are not detected.
pub fn read_xray_workbook(
    path: impl AsRef<Path>,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
    workbook_limits: &WorkbookLimits,
) -> Result<XRayConfig> {
    read_xray_workbook_choosing_evaluator(
        path,
        |_| evaluator_id,
        evaluator_version,
        limits,
        workbook_limits,
    )
}

/// Read a workbook as [`read_xray_workbook`] does, and choose the evaluator ID from its sheets.
///
/// `choose_evaluator` receives the result of [`has_stored_samples`] and returns the evaluator ID: blank for the
/// stored observations, or the ID of a registered model. The file is parsed once.
///
/// # Errors
///
/// The errors of [`read_xray_workbook`].
pub fn read_xray_workbook_choosing_evaluator<'a>(
    path: impl AsRef<Path>,
    choose_evaluator: impl FnOnce(bool) -> &'a str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
    workbook_limits: &WorkbookLimits,
) -> Result<XRayConfig> {
    let path = path.as_ref();
    let (data, fills) =
        read_workbook_with_cell_fills(path, workbook_limits, &[], QUANTITIES_SHEET)?;
    let source = source_workbook(path, workbook_limits.zip.max_file_bytes)?;
    let evaluator_id = choose_evaluator(has_stored_samples(&data));
    let mut config =
        configuration_with_fills(&data, evaluator_id, evaluator_version, limits, None, &fills)?;
    config.source_workbook = Some(source);
    Ok(config)
}

/// Read a workbook and use `sample_data` as the stored observations, without reading its `Stored Samples` sheet.
///
/// Use it when that sheet is large or malformed. The other sheets must be valid. The reader skips the
/// `physical_feasibility_columns` value, so a malformed value does not fail. The structural bounds of
/// `workbook_limits` still count every sheet. The result holds the file identity, as for [`read_xray_workbook`].
///
/// # Errors
///
/// The errors of [`read_xray_workbook`].
pub fn read_xray_workbook_with_samples(
    path: impl AsRef<Path>,
    limits: &XRayResourceLimits,
    workbook_limits: &WorkbookLimits,
    sample_data: crate::XRaySampleData,
) -> Result<XRayConfig> {
    let path = path.as_ref();
    let (data, fills) = read_workbook_with_cell_fills(
        path,
        workbook_limits,
        &[STORED_SAMPLES_SHEET],
        QUANTITIES_SHEET,
    )?;
    let source = source_workbook(path, workbook_limits.zip.max_file_bytes)?;
    let mut config = configuration_with_fills(&data, "", "", limits, Some(sample_data), &fills)?;
    config.source_workbook = Some(source);
    Ok(config)
}

/// The last whole second that Python `datetime` represents, 9999-12-31T23:59:59Z, in seconds after the Unix epoch.
const LAST_UTC_SECOND: u64 = 253_402_300_799;

/// Return the [`SourceWorkbook`] record of a file that passed the bounded workbook read.
///
/// The digest streams the file in chunks of 1 MiB, so the memory does not grow with the file.
/// Errors: `Io` when the file cannot be resolved, opened, or read; `InvalidInput` when the file holds more than
/// `max_file_bytes` bytes, because it grew after the workbook read.
fn source_workbook(path: &Path, max_file_bytes: usize) -> Result<SourceWorkbook> {
    use std::io::Read;
    let file_error = |error: std::io::Error| XRayError::Io(format!("workbook identity: {error}"));
    let canonical = std::fs::canonicalize(path).map_err(file_error)?;
    let mut file = std::fs::File::open(&canonical).map_err(file_error)?;
    let metadata = file.metadata().map_err(file_error)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut total = 0usize;
    loop {
        let read = match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(file_error(error)),
        };
        total = total.saturating_add(read);
        if total > max_file_bytes {
            return Err(invalid(
                "the workbook grew beyond zip.max_file_bytes after it was read",
            ));
        }
        digest.update(&buffer[..read]);
    }
    Ok(SourceWorkbook {
        path: identity_path(&canonical),
        size_bytes: metadata.len(),
        modified_utc: metadata.modified().ok().and_then(utc_text),
        sha256: hexadecimal(&digest.finish()),
    })
}

/// Return a canonical path as text without a Windows verbatim prefix.
///
/// `\\?\C:\...` becomes `C:\...`, and `\\?\UNC\server\share\...` becomes `\\server\share\...`, the form
/// that Python `Path.resolve()` gives. Any other path is unchanged. See [`SourceWorkbook::path`].
fn identity_path(path: &Path) -> String {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = text.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        text.into_owned()
    }
}

/// Format a time as `YYYY-MM-DDTHH:MM:SS.fffffffffZ` in UTC, with exact nanoseconds.
///
/// Return `None` outside the range of [`SourceWorkbook::modified_utc`]. The fraction stays an integer, so no
/// rounding changes a digit.
///
/// The date step is the days-to-civil algorithm of Howard Hinnant. It counts whole days since 1970-01-01 and
/// starts each year on March 1, so the leap day is the last day of a year. Leap years then follow from whole
/// 400-year eras of 146,097 days and the 4/100/400 year rules of the proleptic Gregorian calendar.
fn utc_text(time: std::time::SystemTime) -> Option<String> {
    let elapsed = time.duration_since(std::time::UNIX_EPOCH).ok()?;
    let seconds = elapsed.as_secs();
    if seconds > LAST_UTC_SECOND {
        return None;
    }
    let (days, second_of_day) = (seconds / 86_400, seconds % 86_400);
    // Shift the day count so day zero is 0000-03-01.
    let shifted = days + 719_468;
    let era = shifted / 146_097;
    let day_of_era = shifted % 146_097; // 0 to 146,096
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365; // 0 to 399
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100); // 0 to 365
    let month_from_march = (5 * day_of_year + 2) / 153; // 0 = March, 11 = February
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 {
        month_from_march + 3
    } else {
        month_from_march - 9
    };
    let year = era * 400 + year_of_era + u64::from(month <= 2);
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:09}Z",
        second_of_day / 3_600,
        second_of_day / 60 % 60,
        second_of_day % 60,
        elapsed.subsec_nanos()
    ))
}

/// Parse the values of a workbook into a validated configuration.
///
/// `data` is the value tree of a bounded read, such as [`designopt_io::workbook::read_workbook`]. The values follow
/// the [module rules](self#reading-rules). A blank `evaluator_id` selects the `Stored Samples` sheet.
/// `evaluator_version` names the version of the registered evaluator. `limits` become [`XRayConfig::limits`].
/// A value tree has no cell fills; [`read_xray_workbook`] reads them.
///
/// Values that are not given take these defaults:
///
/// - A solution box bound is the one-quarter (lower) or three-quarter (upper) point of the design interval, with
///   the interpolation rule of [`DesignBox::interpolate`](designopt_core::DesignBox::interpolate).
/// - A critical value is `-inf` (lower) or `+inf` (upper), so that side of the requirement is inactive.
/// - A violation color is red. An `Active` flag is `true`.
/// - An empty `Desired Plots` sheet selects every unordered pair of design variables.
/// - A blank, `[]`, or `[ ]` Other Options value keeps the default of [`XRayConfig::new`]. For
///   `retain_raw_measures`, it keeps the value of the `Native Configuration` sheet, when that sheet exists.
/// - The `optimization_options` cell sets its fields over [`XRayConfig::effective_optimization_options`].
///
/// # Errors
///
/// [`XRayError::InvalidInput`] or [`XRayError::Core`] when `limits` are invalid, a sheet or a required column is
/// missing, a value is malformed or out of its domain, an Other Options name is unknown or repeated, a nonblank
/// `evaluator_id` meets stored observations, or the result fails [`XRayConfig::validate`].
pub fn configuration_from_workbook(
    data: &WorkbookData,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
) -> Result<XRayConfig> {
    configuration_from_workbook_with_samples(data, evaluator_id, evaluator_version, limits, None)
}

/// Parse the values of a workbook as [`configuration_from_workbook`] does, with optional replacement observations.
///
/// `Some(sample_data)` replaces the `Stored Samples` sheet and its `physical_feasibility_columns` value, which the
/// reader then ignores. To skip reading a large `Stored Samples` sheet from a file, use
/// [`read_xray_workbook_with_samples`].
///
/// # Errors
///
/// The errors of [`configuration_from_workbook`].
pub fn configuration_from_workbook_with_samples(
    data: &WorkbookData,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
    sample_data: Option<crate::XRaySampleData>,
) -> Result<XRayConfig> {
    configuration_with_fills(
        data,
        evaluator_id,
        evaluator_version,
        limits,
        sample_data,
        &BTreeMap::new(),
    )
}

/// Parse workbook values with the cell fills of the quantity sheet, keyed by zero-based row and column.
/// Return a validated configuration. A blank violation color uses its fill, and red when it has no fill.
fn configuration_with_fills(
    data: &WorkbookData,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
    sample_data: Option<crate::XRaySampleData>,
    fills: &BTreeMap<(usize, usize), [u8; 3]>,
) -> Result<XRayConfig> {
    limits.validate()?;
    let variables = Table::new(
        data,
        "Design Variables",
        &[
            "Variable Name",
            "Display Name",
            "Description",
            "Unit",
            "Design Space Lower Bound",
            "Design Space Upper Bound",
            "Solution Box Lower Bound",
            "Solution Box Upper Bound",
        ],
    )?;
    let parameters = Table::new(
        data,
        "Constant Parameters",
        &[
            "Variable Name",
            "Display Name",
            "Description",
            "Unit",
            "Value",
        ],
    )?;
    let quantities = Table::new(
        data,
        QUANTITIES_SHEET,
        &[
            "Variable Name",
            "Display Name",
            "Description",
            "Unit",
            "Critical Lower Value",
            "Critical Upper Value",
            "Text when violated",
            "Color of points where violated",
        ],
    )?;
    let pairs = Table::new(
        data,
        "Desired Plots",
        &["Design Variable x-axis", "Design Variable y-axis"],
    )?;
    let options = Table::new(data, "Other Options", &["Description", "Value"])?;
    let mut vars = Vec::new();
    for row in &variables.rows {
        let name = variables.text(row, "Variable Name")?;
        let lower = variables.number(row, "Design Space Lower Bound", None)?;
        let upper = variables.number(row, "Design Space Upper Bound", None)?;
        // A bound that is not given is the one-quarter or three-quarter point of the design interval.
        let solution_bound = |column: &str, unit: f64| -> Result<f64> {
            match variables.given_number(row, column)? {
                Some(value) => Ok(value),
                None => interval_point(lower, upper, unit).map_err(|_| {
                    invalid(format!(
                        "variable {name} requires finite ordered design-space bounds"
                    ))
                }),
            }
        };
        let box_lower = solution_bound("Solution Box Lower Bound", 0.25)?;
        let box_upper = solution_bound("Solution Box Upper Bound", 0.75)?;
        let mut variable = DesignVariable::new(name, lower, upper, box_lower, box_upper)?;
        variable.display_name = variables.text(row, "Display Name")?;
        variable.description = variables.text(row, "Description")?;
        variable.unit = variables.text(row, "Unit")?;
        vars.push(variable);
    }
    let mut qs = Vec::new();
    let color_column = quantities.columns[&normalize("Color of points where violated")];
    for (row, sheet_row) in quantities.rows.iter().zip(&quantities.sheet_rows) {
        let mut quantity = QuantityOfInterest::new(
            quantities.text(row, "Variable Name")?,
            quantities.number(row, "Critical Lower Value", Some(f64::NEG_INFINITY))?,
            quantities.number(row, "Critical Upper Value", Some(f64::INFINITY))?,
        )?;
        quantity.display_name = quantities.text(row, "Display Name")?;
        quantity.description = quantities.text(row, "Description")?;
        quantity.unit = quantities.text(row, "Unit")?;
        quantity.violation_text = quantities.text(row, "Text when violated")?;
        let color = quantities.text(row, "Color of points where violated")?;
        if !color.trim().is_empty() {
            quantity.violation_color = parse_color(&color)?;
        } else if let Some(fill) = fills.get(&(*sheet_row, color_column)) {
            quantity.violation_color = *fill;
        }
        if let Some(cell) = quantities.optional(row, "Active") {
            quantity.active = parse_bool(cell)?;
        }
        qs.push(quantity);
    }
    // The optional native sheet preserves physical requirements, advanced options, and diagnostic settings.
    let mut config = if let Some(sheet) = data
        .sheets
        .iter()
        .find(|x| x.name == "Native Configuration")
    {
        let text =
            sheet.rows.get(1).and_then(|r| r.get(1)).ok_or_else(|| {
                invalid("Native Configuration requires its version 1 JSON record")
            })?;
        let mut config: XRayConfig = serde_json::from_str(&cell_text(text)?)
            .map_err(|e| invalid(format!("invalid native configuration JSON: {e}")))?;
        // The shared Other Options take their values only from the Other Options sheet.
        // A blank or absent shared row then gives the default, also when the native sheet holds another value.
        config.reset_shared_workbook_options();
        config
    } else {
        XRayConfig::new(
            vars.clone(),
            qs.clone(),
            if evaluator_id.is_empty() {
                "stored-workbook"
            } else {
                evaluator_id
            },
        )?
    };
    config.variables = vars;
    config.quantities = qs;
    config.evaluator_id = evaluator_id.into();
    // A value tree never carries a file identity, also when a hand-written native sheet holds one.
    // Only the file readers set it, from the file that they read.
    config.source_workbook = None;
    config.evaluator_version = evaluator_version.into();
    config.limits = limits.clone();
    // The native sheet gives only the optimization fields that have no workbook key. See below.
    let native_optimization = config.optimization_options.take();
    config.parameters.clear();
    for row in &parameters.rows {
        let mut parameter = DesignParameter::new(
            parameters.text(row, "Variable Name")?,
            parameters.number(row, "Value", None)?,
        )?;
        parameter.description = parameters.text(row, "Description")?;
        parameter.unit = parameters.text(row, "Unit")?;
        config.parameters.push(parameter);
    }
    config.desired_pairs.clear();
    for row in &pairs.rows {
        let a = pairs.text(row, "Design Variable x-axis")?;
        let b = pairs.text(row, "Design Variable y-axis")?;
        let index = |name: &str| {
            config
                .variables
                .iter()
                .position(|x| x.name == name)
                .ok_or_else(|| invalid(format!("unknown desired-plot variable {name}")))
        };
        config.desired_pairs.push([index(&a)?, index(&b)?]);
    }
    if config.desired_pairs.is_empty() {
        config.desired_pairs = (0..config.variables.len())
            .flat_map(|a| ((a + 1)..config.variables.len()).map(move |b| [a, b]))
            .collect();
    }
    let mut seen = BTreeSet::new();
    let mut physical_columns: Option<Vec<String>> = None;
    let mut optimization_cell = None;
    // The physical limits need the physical quantities, which the Stored Samples step below can still change.
    let mut physical_limits: [Option<Vec<f64>>; 2] = [None, None];
    for row in &options.rows {
        // The Description column holds the option name. Names compare exactly, without case or spacing changes.
        let name = options.text(row, "Description")?;
        if name.trim().is_empty() {
            continue;
        }
        // Check the name before the value, so that an unknown name fails even when its value is blank.
        if !OTHER_OPTION_NAMES.contains(&name.as_str()) {
            return Err(invalid(format!(
                "workbook option '{name}' has no native X-Ray implementation; the native names are {}",
                OTHER_OPTION_NAMES.join(", ")
            )));
        }
        if !seen.insert(name.clone()) {
            return Err(invalid(format!("repeated workbook option: {name}")));
        }
        if name == "physical_feasibility_columns" && sample_data.is_some() {
            continue;
        }
        let cell = options.cell(row, "Value");
        let named = |error: XRayError| with_context(&format!("workbook option '{name}'"), error);
        // Every value is read with the shared literal grammar first. A blank value or an empty matrix sets nothing.
        let Some(literal) = option_literal(cell).map_err(named)? else {
            continue;
        };
        match name.as_str() {
            "physical_feasibility_columns" => {
                physical_columns = Some(physical_names(literal).map_err(named)?);
            }
            "optimization_options" => optimization_cell = Some(batch_literal(cell).map_err(named)?),
            "physical_lower" => {
                physical_limits[0] = Some(physical_limit(cell, literal).map_err(named)?)
            }
            "physical_upper" => {
                physical_limits[1] = Some(physical_limit(cell, literal).map_err(named)?)
            }
            "sampling_options" => {
                config.projection_sampling.options =
                    sampling_options(&batch_literal(cell).map_err(named)?).map_err(named)?;
            }
            "draggable_lines_color" => {
                config.display.draggable_lines_color =
                    Some(style_color(&batch_value(literal)).map_err(named)?)
            }
            "patch_relative_width" => {
                config.display.patch_relative_width = Some(
                    real_number(&real_scalar(cell, literal), |value| value > 0.0)
                        .map_err(|_| invalid("the value must be a finite positive number"))
                        .map_err(named)?,
                )
            }
            "patch_alpha" => {
                config.display.patch_alpha = Some(
                    real_number(&real_scalar(cell, literal), |value| {
                        (0.0..=1.0).contains(&value)
                    })
                    .map_err(|_| invalid("the value must be a number in [0, 1]"))
                    .map_err(named)?,
                )
            }
            "plot_options_valid"
            | "plot_options_bad"
            | "plot_options_physically_infeasible"
            | "plot_options_intervals"
            | "plot_options_box"
            | "axis_labels_options"
            | "legend_options"
            | "draggable_line_options"
            | "patch_options" => {
                let keys = name_value_configuration(&batch_literal(cell).map_err(named)?)
                    .map_err(core_input)
                    .map_err(named)?;
                // The key errors name the option and the key themselves.
                apply_style_option(&mut config.display, &name, &keys)?;
            }
            _ => apply_other_option(&mut config, &name, cell, literal).map_err(named)?,
        }
    }
    let stored_sheet = data
        .sheets
        .iter()
        .find(|sheet| sheet.name == STORED_SAMPLES_SHEET);
    if let Some(samples) = sample_data {
        config.sample_data = Some(samples);
    } else if let Some(sheet) = stored_sheet {
        let names = physical_columns.unwrap_or_default();
        if config
            .physical_quantities
            .iter()
            .map(|item| &item.name)
            .ne(names.iter())
        {
            config.physical_quantities = names
                .iter()
                .map(|name| QuantityOfInterest::new(name, f64::NEG_INFINITY, 0.0))
                .collect::<Result<Vec<_>>>()?;
        }
        config.sample_data = Some(samples_from_sheet(sheet, &config, &names)?);
    } else if physical_columns.is_some_and(|names| !names.is_empty()) {
        return Err(invalid(
            "physical_feasibility_columns requires the Stored Samples sheet",
        ));
    }
    apply_physical_limits(&mut config, physical_limits)?;
    if config.sample_data.is_some() {
        if !evaluator_id.is_empty() {
            return Err(invalid(
                "choose a registered model or stored observations, never both",
            ));
        }
        config.evaluator_id.clear();
        config.evaluator_version.clear();
        config.align_stored_columns()?;
    }
    // The portable optimization fields come only from the `optimization_options` row, over the defaults of the source:
    // `BoxSsoOptions::default()` for a model, and reduced passes with a 200-pass cap for stored observations.
    // `effective_optimization_options` gives these defaults while the configuration holds no options.
    // The native sheet gives only the fields without a workbook key: the performance scoring policy, the performance
    // weights, and the history flag.
    let mut base = config.effective_optimization_options();
    if let Some(native) = &native_optimization {
        base.performance_scoring = native.performance_scoring;
        base.performance_weights = native.performance_weights.clone();
        base.retain_history = native.retain_history;
    }
    config.optimization_options = match optimization_cell {
        Some(cell) => {
            let options = optimization_options(&cell, &base)
                .map_err(|error| with_context("workbook option 'optimization_options'", error))?;
            // The configuration stays the only source of the requirement space, so the cell value moves there.
            config.requirement_space = options.requirement_space;
            Some(options)
        }
        None => native_optimization.map(|_| base),
    };
    config.validate()?;
    Ok(config)
}

/// Set the field of one shared or native Other Options value, other than the two cells that need the whole workbook.
///
/// `literal` is the value under the shared literal grammar. `cell` is the raw cell, which the real-scalar options need
/// for the decimal-comma rule of the numeric sheets. Counts are positive integers, `marker_colors_criterion` and
/// `initial_view` ignore surrounding white space and ASCII letter case, and a Boolean is a Boolean, the number 0 or
/// 1, or the text `true` or `false`.
fn apply_other_option(
    config: &mut XRayConfig,
    name: &str,
    cell: &CellValue,
    literal: SpreadsheetValue,
) -> Result<()> {
    match name {
        "monitor" => config.monitor = positive_integer(&real_scalar(cell, literal))?,
        "maximum_number_of_plots_per_row" => {
            config.maximum_number_of_plots_per_row = positive_integer(&real_scalar(cell, literal))?
        }
        "number_samples_per_plot" => {
            // A quoted empty text selects the automatic count.
            config.samples_per_pair = match real_scalar(cell, literal) {
                SpreadsheetValue::Text(text) if text.is_empty() => {
                    XRayConfig::DEFAULT_SAMPLES_PER_PAIR
                }
                value => positive_integer(&value)?,
            }
        }
        "maximum_evaluation_batch_size" => {
            config.batch_size = positive_integer(&real_scalar(cell, literal))?
        }
        "marker_colors_criterion" => {
            config.marker_criterion = Some(
                match designopt_core::choice!(&option_word(&literal)?, ["worst", "random"]) {
                    Some("worst") => MarkerCriterion::Worst,
                    Some("random") => MarkerCriterion::Random,
                    _ => return Err(invalid("the value must be worst or random")),
                },
            );
        }
        "initial_view" => {
            // Text that is empty after trimming gives the default view.
            let word = option_word(&literal)?;
            config.projection_view = match designopt_core::choice!(&word, ["normal", "matrix"]) {
                Some("normal") => ProjectionView::Normal,
                Some("matrix") => ProjectionView::Matrix,
                _ if word.is_empty() => ProjectionView::Normal,
                _ => return Err(invalid("the value must be normal or matrix")),
            };
        }
        "reuse_transposed_pair_samples" => {
            config.reuse_samples_of_equivalent_pairs = literal_bool(&literal)?
        }
        "reuse_unchanged_projections" => {
            config.reuse_unchanged_projections = literal_bool(&literal)?
        }
        "batch_across_pairs" => config.batch_across_pairs = literal_bool(&literal)?,
        "retain_raw_measures" => config.retain_raw_measures = literal_bool(&literal)?,
        _ => {
            return Err(invalid(format!(
                "workbook option '{name}' is listed but not read; this is a reader defect"
            )));
        }
    }
    Ok(())
}

/// Set one style record of `display` from the keys of its name-value cell, such as `{'marker','D';'s',25}`.
///
/// Input: the option name, one of the nine style rows, and the keys of its cell. `{}` gives no keys, so the record
/// takes its default: every key `None`, the native style. Each key must be a portable key of the group of the
/// option (see `MARKER_KEYS`, `LINE_KEYS`, `TEXT_KEYS`, `LEGEND_KEYS`, and `PATCH_KEYS`). Value rules:
/// `marker` is one of the nine codes, in exact letter case; `s` and `fontsize` are finite positive numbers;
/// `linewidths` and `linewidth` are finite nonnegative numbers; `alpha` is a number in `[0, 1]`; `linestyle` is a
/// line style code or a Matplotlib spelling of one (`solid`, `dashed`, `dashdot`, `dotted`, `None`, `''`, `' '`);
/// a color is color text (`colors::color_from_text`) or a one-row numeric literal of three entries in `[0, 1]`,
/// and the paint keys `facecolors`, `edgecolors`, `facecolor`, and `edgecolor` also accept `none` (no paint).
/// Errors: `InvalidInput` that names the option and the key. An unknown key, such as `zorder`, fails with the list
/// of the native keys, because the window cannot honor it.
fn apply_style_option(
    display: &mut XRayDisplayOptions,
    name: &str,
    keys: &BTreeMap<String, BatchOptionValue>,
) -> Result<()> {
    let allowed: &[&str] = match name {
        "plot_options_valid" | "plot_options_bad" | "plot_options_physically_infeasible" => {
            &MARKER_KEYS
        }
        "plot_options_intervals" | "plot_options_box" | "draggable_line_options" => &LINE_KEYS,
        "axis_labels_options" => &TEXT_KEYS,
        "legend_options" => &LEGEND_KEYS,
        _ => &PATCH_KEYS,
    };
    if let Some(key) = keys.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(invalid(format!(
            "workbook option '{name}' key '{key}' has no native X-Ray implementation; the native keys are {}",
            allowed.join(", ")
        )));
    }
    let style = StyleKeys { name, keys };
    match name {
        "plot_options_valid" => display.plot_options_valid = style.marker_style()?,
        "plot_options_bad" => display.plot_options_bad = style.marker_style()?,
        "plot_options_physically_infeasible" => {
            display.plot_options_physically_infeasible = style.marker_style()?
        }
        "plot_options_intervals" => display.plot_options_intervals = style.line_style()?,
        "plot_options_box" => display.plot_options_box = style.line_style()?,
        "draggable_line_options" => display.draggable_line_options = style.line_style()?,
        "axis_labels_options" => {
            display.axis_labels_options = TextStyleOptions {
                fontsize: style.number("fontsize", Domain::Positive)?,
                color: style.color("color")?,
            }
        }
        "legend_options" => {
            display.legend_options = LegendStyleOptions {
                fontsize: style.number("fontsize", Domain::Positive)?,
            }
        }
        _ => {
            display.patch_options = PatchStyleOptions {
                facecolor: style.paint("facecolor")?,
                edgecolor: style.paint("edgecolor")?,
                linewidth: style.number("linewidth", Domain::Nonnegative)?,
            }
        }
    }
    Ok(())
}

/// The numeric domain of one style key.
#[derive(Clone, Copy)]
enum Domain {
    /// Finite and positive: `s` and `fontsize`.
    Positive,
    /// Finite and nonnegative: `linewidths` and `linewidth`.
    Nonnegative,
    /// In `[0, 1]`: `alpha`.
    Unit,
}

impl Domain {
    /// Return whether `value` lies in this domain. NaN lies in none.
    fn admits(self, value: f64) -> bool {
        match self {
            Self::Positive => value.is_finite() && value > 0.0,
            Self::Nonnegative => value.is_finite() && value >= 0.0,
            Self::Unit => (0.0..=1.0).contains(&value),
        }
    }

    /// Return the requirement text of this domain for an error message.
    fn requirement(self) -> &'static str {
        match self {
            Self::Positive => "must be a finite positive number",
            Self::Nonnegative => "must be a finite nonnegative number",
            Self::Unit => "must be a number in [0, 1]",
        }
    }
}

/// The keys of one style cell, with the option name for the error messages.
struct StyleKeys<'a> {
    name: &'a str,
    keys: &'a BTreeMap<String, BatchOptionValue>,
}

impl StyleKeys<'_> {
    /// Return an input error that names the option and `key`.
    fn error(&self, key: &str, message: &str) -> XRayError {
        invalid(format!(
            "workbook option '{}' key '{key}' {message}",
            self.name
        ))
    }

    /// Read the portable `Axes.scatter` keys.
    fn marker_style(&self) -> Result<MarkerStyleOptions> {
        let marker = match self.keys.get("marker") {
            None => None,
            Some(BatchOptionValue::Text(code)) if MarkerCode::from_name(code).is_some() => {
                MarkerCode::from_name(code)
            }
            Some(_) => {
                return Err(self.error(
                    "marker",
                    "must be one of the marker codes o, s, ^, v, D, x, +, X, P, in this letter case",
                ));
            }
        };
        Ok(MarkerStyleOptions {
            marker,
            s: self.number("s", Domain::Positive)?,
            facecolors: self.paint("facecolors")?,
            edgecolors: self.paint("edgecolors")?,
            linewidths: self.number("linewidths", Domain::Nonnegative)?,
            alpha: self.number("alpha", Domain::Unit)?,
        })
    }

    /// Read the portable `Line2D` keys. `linestyle` also reads the Matplotlib spellings `solid`, `dashed`,
    /// `dashdot`, `dotted`, `None`, `''`, and `' '`, which Matplotlib accepts in a `Line2D` keyword.
    fn line_style(&self) -> Result<LineStyleOptions> {
        let linestyle = match self.keys.get("linestyle") {
            None => None,
            Some(BatchOptionValue::Text(text)) => {
                let code = match text.as_str() {
                    "solid" => "-",
                    "dashed" => "--",
                    "dashdot" => "-.",
                    "dotted" => ":",
                    "None" | "" | " " => "none",
                    other => other,
                };
                Some(LineStyleCode::from_name(code).ok_or_else(|| {
                    self.error("linestyle", "must be -, --, -., :, none, solid, dashed, dashdot, dotted, None, '', or ' '")
                })?)
            }
            Some(_) => {
                return Err(self.error("linestyle", "must be a line style text, such as '--'"));
            }
        };
        Ok(LineStyleOptions {
            color: self.color("color")?,
            linewidth: self.number("linewidth", Domain::Nonnegative)?,
            linestyle,
            alpha: self.number("alpha", Domain::Unit)?,
        })
    }

    /// Read one numeric key in its domain, or `None` when the cell does not hold the key.
    fn number(&self, key: &str, domain: Domain) -> Result<Option<f64>> {
        let Some(value) = self.keys.get(key) else {
            return Ok(None);
        };
        match value {
            BatchOptionValue::Number(number) if domain.admits(*number) => Ok(Some(*number)),
            _ => Err(self.error(key, domain.requirement())),
        }
    }

    /// Read one color key, or `None` when the cell does not hold the key. `none` fails.
    fn color(&self, key: &str) -> Result<Option<[u8; 3]>> {
        self.keys
            .get(key)
            .map(|value| style_color(value).map_err(|error| self.context(key, error)))
            .transpose()
    }

    /// Read one paint key, or `None` when the cell does not hold the key. `none` in any ASCII letter case is no paint.
    fn paint(&self, key: &str) -> Result<Option<PaintColor>> {
        self.keys
            .get(key)
            .map(|value| match value {
                BatchOptionValue::Text(text) if text.trim().eq_ignore_ascii_case("none") => {
                    Ok(PaintColor::None)
                }
                value => style_color(value)
                    .map(PaintColor::Rgb)
                    .map_err(|error| self.context(key, error)),
            })
            .transpose()
    }

    /// Prefix an input error with the option and `key`.
    fn context(&self, key: &str, error: XRayError) -> XRayError {
        with_context(
            &format!("workbook option '{}' key '{key}'", self.name),
            error,
        )
    }
}

/// Read one style color: color text with the rules of `colors::color_from_text`, or a one-row numeric literal of
/// three entries in `[0, 1]`, such as `[1 0 0]`. Output: the channels `round(255 * value)`.
///
/// A one-column literal, such as `[1;0;0]`, fails, because the Matplotlib style keywords reject a three-by-one
/// matrix. The violation color (see `parse_color`) accepts both forms.
fn style_color(value: &BatchOptionValue) -> Result<[u8; 3]> {
    match value {
        BatchOptionValue::Text(text) => color_bytes(crate::colors::color_from_text(text)?),
        BatchOptionValue::Matrix(values) if values.nrows() == 1 && values.ncols() == 3 => {
            color_bytes([values[(0, 0)], values[(0, 1)], values[(0, 2)]])
        }
        _ => Err(invalid(
            "a color must be color text or a one-row literal of three entries in [0, 1], such as [1 0 0]",
        )),
    }
}

/// Convert one value of the shared literal grammar to the batch value form of the name-value reader.
fn batch_value(value: SpreadsheetValue) -> BatchOptionValue {
    match value {
        SpreadsheetValue::Number(value) => BatchOptionValue::Number(value),
        SpreadsheetValue::Bool(value) => BatchOptionValue::Boolean(value),
        SpreadsheetValue::Text(value) => BatchOptionValue::Text(value),
        SpreadsheetValue::Matrix(value) => BatchOptionValue::Matrix(value),
        SpreadsheetValue::Cells(rows) => BatchOptionValue::Cells(
            rows.into_iter()
                .map(|row| row.into_iter().map(batch_value).collect())
                .collect(),
        ),
    }
}

/// Return a finite real number that `admitted` accepts. Any other value fails.
fn real_number(value: &SpreadsheetValue, admitted: impl Fn(f64) -> bool) -> Result<f64> {
    match value {
        SpreadsheetValue::Number(number) if number.is_finite() && admitted(*number) => Ok(*number),
        _ => Err(invalid("the value is outside its domain")),
    }
}

/// Read a `physical_lower` or `physical_upper` value: a real scalar with the decimal-comma rule, or a one-row or
/// one-column numeric matrix, such as `[-1 -2]`. Output: the entries in order; one entry applies to every physical
/// quantity. NaN fails. Signed infinities read; the quantity check later rejects a restrictive infinity.
fn physical_limit(cell: &CellValue, literal: SpreadsheetValue) -> Result<Vec<f64>> {
    let entries = match real_scalar(cell, literal) {
        SpreadsheetValue::Number(value) => vec![value],
        SpreadsheetValue::Matrix(values) if values.nrows() == 1 || values.ncols() == 1 => {
            values.iter().copied().collect()
        }
        _ => Vec::new(),
    };
    if entries.is_empty() || entries.iter().any(|value| value.is_nan()) {
        return Err(invalid(
            "the value must be a real scalar or a one-row or one-column numeric matrix without NaN, such as [-1 -2]",
        ));
    }
    Ok(entries)
}

/// Set the limits of the physical quantities from the `physical_lower` and `physical_upper` rows, in this order.
///
/// Input: the entries of each row that the workbook holds. One entry sets that limit of every physical quantity;
/// otherwise the row needs one entry per physical quantity, in their order. A row without physical quantities and
/// with one entry has no effect. The configuration check afterward rejects a lower limit above its upper limit,
/// a lower limit of `+inf`, and an upper limit of `-inf`.
fn apply_physical_limits(config: &mut XRayConfig, limits: [Option<Vec<f64>>; 2]) -> Result<()> {
    let count = config.physical_quantities.len();
    for (upper, (name, entries)) in [false, true]
        .into_iter()
        .zip(["physical_lower", "physical_upper"].into_iter().zip(limits))
    {
        let Some(entries) = entries else {
            continue;
        };
        if entries.len() != 1 && entries.len() != count {
            return Err(invalid(format!(
                "{name} has {} entries; the configuration has {count} physical feasibility {}",
                entries.len(),
                if count == 1 { "quantity" } else { "quantities" }
            )));
        }
        for (index, quantity) in config.physical_quantities.iter_mut().enumerate() {
            let value = entries[if entries.len() == 1 { 0 } else { index }];
            if upper {
                quantity.upper = value;
            } else {
                quantity.lower = value;
            }
        }
    }
    Ok(())
}

/// Convert a `sampling_options` name-value cell to the JSON object of `ProjectionSampling::options`.
///
/// A finite whole number with magnitude at most `2^53` is a JSON integer, another finite number a JSON float, text a
/// string, and a Boolean a Boolean. A numeric matrix
/// with one row or one column is an array of its converted entries; a matrix with several rows and columns is an
/// array of row arrays; an empty matrix is `null`. A one-row cell is an array of its converted entries, and a cell
/// with several rows is an array of row arrays. A nonfinite number fails, because strict JSON has no form for it.
/// `ProjectionSampling::validate` then checks the options for the sampler.
fn sampling_options(value: &BatchOptionValue) -> Result<serde_json::Value> {
    let mut object = serde_json::Map::new();
    for (key, value) in name_value_configuration(value).map_err(core_input)? {
        let converted =
            sampler_json(&value).map_err(|error| with_context(&format!("key '{key}'"), error))?;
        object.insert(key, converted);
    }
    Ok(serde_json::Value::Object(object))
}

/// Convert one value of a `sampling_options` cell to JSON with the rules of `sampling_options`.
fn sampler_json(value: &BatchOptionValue) -> Result<serde_json::Value> {
    use serde_json::Value;
    let number = |value: f64| -> Result<Value> {
        if !value.is_finite() {
            return Err(invalid("JSON sampler options hold finite numbers"));
        }
        // 2^53 keeps every whole number exact in f64, and a JSON integer must fit i64.
        if value.fract() == 0.0 && value.abs() <= 9_007_199_254_740_992.0 {
            return Ok(Value::from(value as i64));
        }
        Ok(serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number))
    };
    Ok(match value {
        BatchOptionValue::Blank => Value::Null,
        BatchOptionValue::Boolean(flag) => Value::Bool(*flag),
        BatchOptionValue::Number(value) => number(*value)?,
        BatchOptionValue::Text(text) => Value::String(text.clone()),
        BatchOptionValue::Matrix(values) if values.is_empty() => Value::Null,
        BatchOptionValue::Matrix(values) if values.nrows() == 1 || values.ncols() == 1 => {
            Value::Array(
                values
                    .iter()
                    .map(|value| number(*value))
                    .collect::<Result<_>>()?,
            )
        }
        BatchOptionValue::Matrix(values) => Value::Array(
            values
                .rows()
                .into_iter()
                .map(|row| {
                    row.iter()
                        .map(|value| number(*value))
                        .collect::<Result<Vec<_>>>()
                        .map(Value::Array)
                })
                .collect::<Result<_>>()?,
        ),
        BatchOptionValue::Cells(rows) if rows.len() == 1 => {
            Value::Array(rows[0].iter().map(sampler_json).collect::<Result<_>>()?)
        }
        BatchOptionValue::Cells(rows) => Value::Array(
            rows.iter()
                .map(|row| {
                    row.iter()
                        .map(sampler_json)
                        .collect::<Result<Vec<_>>>()
                        .map(Value::Array)
                })
                .collect::<Result<_>>()?,
        ),
    })
}

/// Read one Other Options value with the shared spreadsheet literal grammar.
/// A numeric or Boolean cell keeps its value, and text is parsed. Return `None` for a value that sets nothing:
/// a blank cell, white-space text, or an empty matrix (`[]` or `[ ]`). Error and date cells fail.
fn option_literal(cell: &CellValue) -> Result<Option<SpreadsheetValue>> {
    if blank(cell) {
        return Ok(None);
    }
    Ok(match cell_literal(cell)? {
        SpreadsheetValue::Matrix(values) if values.is_empty() => None,
        value => Some(value),
    })
}

/// Read one workbook cell as a shared spreadsheet literal. A numeric or Boolean cell keeps its value.
/// Text is parsed with the default literal limits; a malformed literal fails. An empty cell is empty text.
fn cell_literal(cell: &CellValue) -> Result<SpreadsheetValue> {
    match cell {
        CellValue::Empty => Ok(SpreadsheetValue::Text(String::new())),
        CellValue::Number(value) => Ok(SpreadsheetValue::Number(*value)),
        CellValue::Bool(value) => Ok(SpreadsheetValue::Bool(*value)),
        CellValue::Text(text) => {
            parse_spreadsheet_value(text, &LiteralLimits::default()).map_err(core_input)
        }
        CellValue::Error(error) => Err(invalid(format!("workbook cell error: {error}"))),
        CellValue::DateTime(_) => Err(invalid("date cells are not X-Ray option values")),
    }
}

/// Apply the decimal-comma rule of the numeric sheets to a real-scalar Other Options value.
///
/// A text cell that does not start with `[` is trimmed, and each comma becomes a period. If the result is one number
/// token of the shared grammar, the value is that number: `2,0` is 2 and `1,000` is 1, so thousands separators are
/// not supported. Otherwise, the literal value of the original text stays, and the option check rejects it.
/// A text that starts with `[` stays a literal matrix, in which a comma separates entries.
fn real_scalar(cell: &CellValue, literal: SpreadsheetValue) -> SpreadsheetValue {
    if let CellValue::Text(text) = cell {
        let text = text.trim();
        if !text.starts_with('[')
            && let Some(number) = number_token(&text.replace(',', "."))
        {
            return SpreadsheetValue::Number(number);
        }
    }
    literal
}

/// Return the number of one number token of the shared spreadsheet literal grammar, or `None` for any other text.
/// The token is an optional sign, ASCII digits with an optional decimal point, and an optional `e`, `E`, `d`, or `D`
/// exponent, or `inf`, `infinity`, or `nan` in any ASCII letter case. A decimal overflow gives a signed infinity.
fn number_token(text: &str) -> Option<f64> {
    match parse_spreadsheet_value(text, &LiteralLimits::default()) {
        Ok(SpreadsheetValue::Number(value)) => Some(value),
        _ => None,
    }
}

/// Return a count from a number that is a finite whole number of at least 1. Any other value fails.
fn positive_integer(value: &SpreadsheetValue) -> Result<usize> {
    match value {
        SpreadsheetValue::Number(number)
            if number.is_finite()
                && *number >= 1.0
                && number.fract() == 0.0
                && *number < usize::MAX as f64 =>
        {
            Ok(*number as usize)
        }
        _ => Err(invalid("the value must be a positive integer")),
    }
}

/// Return the text of an enumerated option without its surrounding white space. The caller matches it under the
/// choice-name rule of `designopt_core::choice_names`. Quoted text is allowed. A value that is not text fails.
fn option_word(value: &SpreadsheetValue) -> Result<String> {
    match value {
        SpreadsheetValue::Text(text) => Ok(text.trim().to_owned()),
        _ => Err(invalid("the value must be text")),
    }
}

/// Return a Boolean from a Boolean, the number 0 or 1, or text that is `true` or `false` after the surrounding
/// white space is removed, in any ASCII letter case. Quoted text is allowed, such as `'TRUE'`.
/// Other values fail, for example `yes`, `on`, 2, or `1,0`.
fn literal_bool(value: &SpreadsheetValue) -> Result<bool> {
    match value {
        SpreadsheetValue::Bool(flag) => Ok(*flag),
        SpreadsheetValue::Number(number) if *number == 1.0 => Ok(true),
        SpreadsheetValue::Number(number) if *number == 0.0 => Ok(false),
        SpreadsheetValue::Text(text) => match text.trim().to_ascii_lowercase().as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(invalid("the value must be true or false, or 1 or 0")),
        },
        _ => Err(invalid("the value must be true or false, or 1 or 0")),
    }
}

/// Read the `physical_feasibility_columns` names from the value under the shared literal grammar.
///
/// One text value gives one name. A cell with one row, such as `{'mass','cost'}`, or one entry per row,
/// such as `{'mass';'cost'}`, gives its names in row order. `{}` gives no names. Quotes are removed, and unquoted
/// text keeps its original white space. A number, a Boolean, a numeric matrix, a nontext entry, a nested container,
/// a cell with several rows and columns, an empty or white-space name, and a repeated name fail.
/// A JSON list such as `["mass"]` is a malformed numeric matrix, so it fails before this function.
fn physical_names(literal: SpreadsheetValue) -> Result<Vec<String>> {
    let entries = match literal {
        SpreadsheetValue::Text(name) => vec![SpreadsheetValue::Text(name)],
        SpreadsheetValue::Cells(rows)
            if rows.len() <= 1 || rows.iter().all(|row| row.len() == 1) =>
        {
            rows.into_iter().flatten().collect()
        }
        _ => {
            return Err(invalid(
                "the value must be one name or a one-row or one-column cell of names, such as {'mass','cost'}",
            ));
        }
    };
    let mut names = Vec::with_capacity(entries.len());
    for entry in entries {
        let SpreadsheetValue::Text(name) = entry else {
            return Err(invalid("each physical column name must be text"));
        };
        if name.trim().is_empty() {
            return Err(invalid("a physical column name is empty"));
        }
        if names.contains(&name) {
            return Err(invalid(format!("repeated physical column name {name}")));
        }
        names.push(name);
    }
    Ok(names)
}

/// Read an `optimization_options` text cell as a batch literal for the name-value reader. Other cell types fail.
fn batch_literal(cell: &CellValue) -> Result<BatchOptionValue> {
    match cell {
        CellValue::Text(text) => {
            parse_batch_option(text, &BatchTableOptions::default()).map_err(core_input)
        }
        _ => Err(invalid(
            "the value must be a name-value cell, such as {'trimming_slack',0.25}",
        )),
    }
}

/// Build the optimization options of the `optimization_options` name-value cell over `base`, the source defaults.
///
/// The names are box batch-table columns, compared exactly, and the values follow the batch-table cell rules of
/// `designopt_sso::batch`, through `prepare_box_options`. A name that is not a box column fails.
/// `requirement_space` is one of these columns. The caller copies its value to `XRayConfig::requirement_space`.
fn optimization_options(cell: &BatchOptionValue, base: &BoxSsoOptions) -> Result<BoxSsoOptions> {
    let configuration = name_value_configuration(cell).map_err(core_input)?;
    prepare_box_options(&configuration, base).map_err(core_input)
}

/// Return the point at unit coordinate `unit` of the interval `[lower, upper]`, with the interpolation rule of
/// `DesignBox::interpolate`. For bounds of the same sign, the point is `lower + unit * (upper - lower)`.
/// For opposite signs, it is `(1 - unit) * lower + unit * upper`. Equal bounds give the bound.
/// Input domain: finite `lower <= upper` and `unit` in `[0, 1]`. Another interval gives an input error.
fn interval_point(lower: f64, upper: f64, unit: f64) -> Result<f64> {
    let interval = DesignBox::new(ndarray::array![lower], ndarray::array![upper])?;
    Ok(interval.interpolate(ndarray::array![[unit]].view())?[(0, 0)])
}

/// Add a context prefix to an invalid-input message. Other error categories stay unchanged.
fn with_context(context: &str, error: XRayError) -> XRayError {
    match error {
        XRayError::InvalidInput(message) => invalid(format!("{context}: {message}")),
        XRayError::Core(designopt_core::DesignOptError::InvalidInput(message)) => {
            invalid(format!("{context}: {message}"))
        }
        other => other,
    }
}

/// Convert a core error. An invalid-input message becomes an X-Ray invalid input without the category prefix.
/// Other error categories stay core errors.
fn core_input(error: designopt_core::DesignOptError) -> XRayError {
    match error {
        designopt_core::DesignOptError::InvalidInput(message) => invalid(message),
        other => XRayError::Core(other),
    }
}

/// Write the portable fields of box options as the text of an `optimization_options` name-value cell.
///
/// The cell has rows of two entries, one per box batch-table column, in name order, such as
/// `{'adaptive_growth',true;...;'trimming_slack',0.5}`. The cell leaves out `minimum_growth_exponent`: its shared
/// form is the nested `growth_adaptation_options` cell, which this writer does not write. The "Native Configuration"
/// sheet keeps the full options record with the exponent. `requirement_space` equals `XRayConfig::requirement_space` for valid options.
/// `save_labels` gives the five label columns. `None` caps and empty schedules are `[]`. Enumerated values and
/// `growth_adaptation` are quoted text. Both implementations read the cell back to the same fields.
/// A count above 2^53 has no exact spreadsheet number, so it fails instead of changing.
fn optimization_options_text(options: &BoxSsoOptions) -> Result<String> {
    let exact = |value: usize| -> Result<f64> {
        // Compare the integers: the conversion to f64 rounds 2^53 + 1 down to 2^53.
        if value as u128 > 1_u128 << 53 {
            return Err(invalid(format!(
                "optimization count {value} has no exact spreadsheet number"
            )));
        }
        Ok(value as f64)
    };
    let count = |value: usize| exact(value).map(SpreadsheetValue::Number);
    let empty = || SpreadsheetValue::Matrix(ndarray::Array2::zeros((0, 0)));
    let cap = |value: Option<usize>| value.map_or_else(|| Ok(empty()), count);
    let schedule = |values: &[usize]| -> Result<SpreadsheetValue> {
        if values.is_empty() {
            return Ok(empty());
        }
        let entries = values
            .iter()
            .map(|value| exact(*value))
            .collect::<Result<Vec<_>>>()?;
        Ok(SpreadsheetValue::Matrix(
            ndarray::Array2::from_shape_vec((1, entries.len()), entries)
                .map_err(|error| invalid(error.to_string()))?,
        ))
    };
    let number = SpreadsheetValue::Number;
    let flag = SpreadsheetValue::Bool;
    let word = |value: &str| SpreadsheetValue::Text(value.into());
    let labels = options.save_labels;
    // A sorted map gives the name order.
    let entries: BTreeMap<&str, SpreadsheetValue> = [
        ("adaptive_growth", flag(options.adaptive_growth)),
        ("apply_leanness", word(options.apply_leanness.as_str())),
        ("consolidation_purity", number(options.consolidation_purity)),
        (
            "consolidation_samples",
            schedule(&options.consolidation_samples)?,
        ),
        (
            "do_not_adapt_on_full_purity",
            flag(options.do_not_adapt_on_full_purity),
        ),
        (
            "exploration_geometry_tolerance",
            number(options.exploration_geometry_tolerance),
        ),
        ("exploration_purity", number(options.exploration_purity)),
        (
            "exploration_samples",
            schedule(&options.exploration_samples)?,
        ),
        (
            "fixed_consolidation_iterations",
            flag(options.fixed_consolidation_iterations),
        ),
        (
            "fixed_exploration_iterations",
            flag(options.fixed_exploration_iterations),
        ),
        (
            "growth_adaptation",
            word(options.growth_adaptation.as_str()),
        ),
        ("growth_rate", number(options.growth_rate)),
        ("leanness_order", word(options.leanness_order.as_str())),
        (
            "maximum_consolidation_evaluations",
            cap(options.maximum_consolidation_evaluations)?,
        ),
        (
            "maximum_consolidation_iterations",
            cap(options.maximum_consolidation_iterations)?,
        ),
        (
            "maximum_exploration_evaluations",
            cap(options.maximum_exploration_evaluations)?,
        ),
        (
            "maximum_exploration_iterations",
            cap(options.maximum_exploration_iterations)?,
        ),
        (
            "maximum_function_evaluations",
            cap(options.maximum_function_evaluations)?,
        ),
        (
            "maximum_growth_factor",
            number(options.maximum_growth_factor),
        ),
        ("maximum_growth_rate", number(options.maximum_growth_rate)),
        ("maximum_iterations", cap(options.maximum_iterations)?),
        (
            "maximum_purity_for_adaptation",
            number(options.maximum_purity_for_adaptation),
        ),
        (
            "maximum_trimming_passes",
            cap(options.trimming.maximum_passes)?,
        ),
        (
            "minimum_growth_factor",
            number(options.minimum_growth_factor),
        ),
        ("minimum_growth_rate", number(options.minimum_growth_rate)),
        (
            "minimum_purity_for_adaptation",
            number(options.minimum_purity_for_adaptation),
        ),
        ("minimum_purity_reset", number(options.minimum_purity_reset)),
        ("number_samples", count(options.number_samples)?),
        (
            "requirement_space",
            word(options.requirement_space.as_str()),
        ),
        (
            "save_candidate_box_after_trim",
            flag(options.save_candidate_box_after_trim),
        ),
        (
            "save_candidate_box_before_trim",
            flag(options.save_candidate_box_before_trim),
        ),
        ("save_design_score", flag(labels)),
        (
            "save_evaluated_samples",
            flag(options.save_evaluated_samples),
        ),
        ("save_evaluation", flag(options.save_evaluation)),
        (
            "save_evaluation_metadata",
            flag(options.save_evaluation_metadata),
        ),
        ("save_geometry_change", flag(options.save_geometry_change)),
        ("save_is_acceptable", flag(labels)),
        ("save_is_good_performance", flag(labels)),
        ("save_is_physically_feasible", flag(labels)),
        ("save_is_useful", flag(labels)),
        (
            "target_accepted_fraction",
            number(options.target_accepted_fraction),
        ),
        ("trimming_order", word(options.trimming_order.as_str())),
        ("trimming_passes", word(options.trimming.passes.as_str())),
        ("trimming_slack", number(options.trimming.slack)),
    ]
    .into_iter()
    .collect();
    let rows = entries
        .into_iter()
        .map(|(name, value)| vec![word(name), value])
        .collect();
    format_spreadsheet_value(&SpreadsheetValue::Cells(rows), &LiteralLimits::default())
        .map_err(core_input)
}

/// Convert a valid configuration to the values of a workbook: the five shared sheets, the `Native Configuration`
/// sheet, and the `Stored Samples` sheet when the configuration holds stored observations.
///
/// Violation colors are `#rrggbb` text, so they do not depend on cell formatting. The `Native Configuration` sheet
/// holds the full JSON record without the stored observations. The `Other Options` rows use the shared spreadsheet
/// literal grammar, so both implementations read the same values. [`configuration_from_workbook`] reads the result
/// back, given the same evaluator identity and limits.
///
/// The `Other Options` sheet holds, in this order:
///
/// 1. the rows `monitor`, `maximum_number_of_plots_per_row`, `number_samples_per_plot`,
///    `marker_colors_criterion` (when set), `initial_view`, `reuse_transposed_pair_samples`,
///    `reuse_unchanged_projections`, and `batch_across_pairs`;
/// 2. `optimization_options`, when the configuration holds optimization options or a requirement space other than
///    `Omega2`;
/// 3. `maximum_evaluation_batch_size`;
/// 4. `sampling_options` when the sampler holds options, each display option that differs from its default, and
///    `physical_lower` and `physical_upper` when physical quantities exist;
/// 5. `physical_feasibility_columns`, for stored observations.
///
/// # Errors
///
/// [`XRayError::InvalidInput`] or [`XRayError::Core`] when the configuration fails [`XRayConfig::validate`], a
/// count exceeds 2^53, the stored design and measure names are not distinct, or a sampler option has no
/// spreadsheet literal that reads back to the same JSON value.
pub fn configuration_workbook(config: &XRayConfig) -> Result<WorkbookData> {
    config.validate()?;
    let text = |value: &str| CellValue::Text(value.into());
    let number = CellValue::Number;
    let mut variables = Sheet {
        name: "Design Variables".into(),
        rows: vec![headers(&[
            "Variable Name",
            "Display Name",
            "Description",
            "Unit",
            "Design Space Lower Bound",
            "Design Space Upper Bound",
            "Solution Box Lower Bound",
            "Solution Box Upper Bound",
        ])],
    };
    for v in &config.variables {
        variables.rows.push(vec![
            text(&v.name),
            text(&v.display_name),
            text(&v.description),
            text(&v.unit),
            number(v.lower),
            number(v.upper),
            number(v.box_lower),
            number(v.box_upper),
        ]);
    }
    let mut parameters = Sheet {
        name: "Constant Parameters".into(),
        rows: vec![headers(&[
            "Variable Name",
            "Display Name",
            "Description",
            "Unit",
            "Value",
        ])],
    };
    for p in &config.parameters {
        parameters.rows.push(vec![
            text(&p.name),
            text(&p.name),
            text(&p.description),
            text(&p.unit),
            number(p.value),
        ]);
    }
    let mut quantities = Sheet {
        name: "Quantities of Interest".into(),
        rows: vec![headers(&[
            "Variable Name",
            "Display Name",
            "Description",
            "Unit",
            "Critical Lower Value",
            "Critical Upper Value",
            "Text when violated",
            "Color of points where violated",
            "Active",
        ])],
    };
    for q in &config.quantities {
        let [r, g, b] = q.violation_color;
        quantities.rows.push(vec![
            text(&q.name),
            text(&q.display_name),
            text(&q.description),
            text(&q.unit),
            if q.lower.is_finite() {
                number(q.lower)
            } else {
                CellValue::Empty
            },
            if q.upper.is_finite() {
                number(q.upper)
            } else {
                CellValue::Empty
            },
            text(&q.violation_text),
            text(&format!("#{r:02x}{g:02x}{b:02x}")),
            CellValue::Bool(q.active),
        ]);
    }
    let mut pairs = Sheet {
        name: "Desired Plots".into(),
        rows: vec![headers(&[
            "Design Variable x-axis",
            "Design Variable y-axis",
        ])],
    };
    for &[a, b] in &config.desired_pairs {
        pairs.rows.push(vec![
            text(&config.variables[a].name),
            text(&config.variables[b].name),
        ]);
    }
    let mut options = Sheet {
        name: "Other Options".into(),
        rows: vec![
            headers(&["Description", "Value"]),
            vec![text("monitor"), number(config.monitor as f64)],
            vec![
                text("maximum_number_of_plots_per_row"),
                number(config.maximum_number_of_plots_per_row as f64),
            ],
            vec![
                text("number_samples_per_plot"),
                number(config.samples_per_pair as f64),
            ],
        ],
    };
    // The common bad class (`None`) has no workbook value, so its row is left out and the workbook reads `worst`.
    if let Some(criterion) = config.marker_criterion {
        options.rows.push(vec![
            text("marker_colors_criterion"),
            text(match criterion {
                MarkerCriterion::Worst => "worst",
                MarkerCriterion::Random => "random",
            }),
        ]);
    }
    options.rows.push(vec![
        text("initial_view"),
        text(match config.projection_view {
            ProjectionView::Normal => "normal",
            ProjectionView::Matrix => "matrix",
        }),
    ]);
    options.rows.push(vec![
        text("reuse_transposed_pair_samples"),
        CellValue::Bool(config.reuse_samples_of_equivalent_pairs),
    ]);
    options.rows.push(vec![
        text("reuse_unchanged_projections"),
        CellValue::Bool(config.reuse_unchanged_projections),
    ]);
    options.rows.push(vec![
        text("batch_across_pairs"),
        CellValue::Bool(config.batch_across_pairs),
    ]);
    // The row gives the portable optimization fields. The native sheet keeps the others.
    // The row is the only workbook source of the requirement space, so a configuration without options but with
    // another requirement space writes its effective options. They read back with the same effect.
    if config.optimization_options.is_some()
        || config.requirement_space != RequirementSpace::default()
    {
        options.rows.push(vec![
            text("optimization_options"),
            text(&optimization_options_text(
                &config.effective_optimization_options(),
            )?),
        ]);
    }
    options.rows.push(vec![
        text("maximum_evaluation_batch_size"),
        number(exact_count(config.batch_size)?),
    ]);
    for (name, value) in shared_option_rows(config)? {
        options.rows.push(vec![text(name), value]);
    }
    // Stored rows live in their named worksheet, rather than a duplicate giant JSON cell.
    let configuration_metadata = XRayConfig {
        variables: config.variables.clone(),
        quantities: config.quantities.clone(),
        physical_quantities: config.physical_quantities.clone(),
        parameters: config.parameters.clone(),
        desired_pairs: config.desired_pairs.clone(),
        evaluator_id: config.evaluator_id.clone(),
        evaluator_version: config.evaluator_version.clone(),
        sample_data: None,
        projection_sampling: config.projection_sampling.clone(),
        monitor: config.monitor,
        maximum_number_of_plots_per_row: config.maximum_number_of_plots_per_row,
        projection_view: config.projection_view,
        reuse_samples_of_equivalent_pairs: config.reuse_samples_of_equivalent_pairs,
        reuse_unchanged_projections: config.reuse_unchanged_projections,
        batch_across_pairs: config.batch_across_pairs,
        samples_per_pair: config.samples_per_pair,
        batch_size: config.batch_size,
        requirement_space: config.requirement_space,
        marker_criterion: config.marker_criterion,
        retain_raw_measures: config.retain_raw_measures,
        optimization_options: config.optimization_options.clone(),
        limits: config.limits.clone(),
        display: config.display.clone(),
        performance_deficit_options: config.performance_deficit_options.clone(),
        physical_deficit_options: config.physical_deficit_options.clone(),
        // The identity describes a read file, not the workbook that this function writes.
        source_workbook: None,
    };
    let native = Sheet {
        name: "Native Configuration".into(),
        rows: vec![
            headers(&["Schema", "Configuration JSON"]),
            vec![
                text("designopt-xray-v1"),
                text(
                    &serde_json::to_string(&configuration_metadata)
                        .map_err(|e| invalid(e.to_string()))?,
                ),
            ],
        ],
    };
    let mut stored = None;
    if let Some(data) = &config.sample_data {
        let names: Vec<&str> = config
            .variables
            .iter()
            .map(|item| item.name.as_str())
            .chain(config.quantities.iter().map(|item| item.name.as_str()))
            .chain(
                config
                    .physical_quantities
                    .iter()
                    .map(|item| item.name.as_str()),
            )
            .collect();
        if names.iter().copied().collect::<BTreeSet<_>>().len() != names.len() {
            return Err(invalid(
                "Stored Samples design and measure names must be distinct",
            ));
        }
        let mut sheet = Sheet {
            name: "Stored Samples".into(),
            rows: vec![headers(&names)],
        };
        for row in 0..data.number_rows() {
            sheet.rows.push(
                data.design_samples()
                    .row(row)
                    .iter()
                    .chain(data.performance_measures().row(row).iter())
                    .chain(data.physical_measures().row(row).iter())
                    .map(|value| {
                        if value.is_finite() {
                            CellValue::Number(*value)
                        } else {
                            CellValue::Text(value.to_string())
                        }
                    })
                    .collect(),
            );
        }
        // A one-row cell of quoted names, such as {'mass','cost'}, or {} without physical columns.
        let names: Vec<SpreadsheetValue> = config
            .physical_quantities
            .iter()
            .map(|item| SpreadsheetValue::Text(item.name.clone()))
            .collect();
        let cell = SpreadsheetValue::Cells(if names.is_empty() {
            vec![]
        } else {
            vec![names]
        });
        options.rows.push(vec![
            text("physical_feasibility_columns"),
            text(&format_spreadsheet_value(&cell, &LiteralLimits::default()).map_err(core_input)?),
        ]);
        stored = Some(sheet);
    }
    let mut sheets = vec![variables, parameters, quantities, pairs, options, native];
    if let Some(sheet) = stored {
        sheets.push(sheet);
    }
    Ok(WorkbookData { sheets })
}

/// Return a count as an exact spreadsheet number. A count above 2^53 has no exact `f64`, so it fails.
fn exact_count(value: usize) -> Result<f64> {
    // Compare the integers: the conversion to f64 rounds 2^53 + 1 down to 2^53.
    if value as u128 > 1_u128 << 53 {
        return Err(invalid(format!(
            "count {value} has no exact spreadsheet number"
        )));
    }
    Ok(value as f64)
}

/// Return the Other Options rows of the sampler options, the display options, and the physical limits, in the order
/// of `OTHER_OPTION_NAMES`.
///
/// Rows: `sampling_options` when the options object is nonempty (see `sampling_options_cell`); each style record
/// that differs from its default, as a one-row name-value cell with its set keys in the field order of its record,
/// such as `{'marker','D','s',25}` (colors as `#rrggbb` text, `none` and codes as text); `draggable_lines_color`
/// as `#rrggbb` text, and `patch_relative_width` and `patch_alpha` as numbers, when set; and `physical_lower` and
/// `physical_upper` when physical quantities exist. A limit is one number when every physical quantity has the
/// same value of it, as for the defaults `-inf` and `0`, and a one-row matrix otherwise. Each limit is literal text,
/// so an infinite limit is the text `-inf`, not a numeric cell. Each row reads back to the same value.
fn shared_option_rows(config: &XRayConfig) -> Result<Vec<(&'static str, CellValue)>> {
    let display = &config.display;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let text = |value: &str| Some(SpreadsheetValue::Text(value.into()));
    let color = |rgb: Option<[u8; 3]>| rgb.and_then(|rgb| text(&hex(rgb)));
    let paint = |paint: Option<PaintColor>| match paint? {
        PaintColor::None => text("none"),
        PaintColor::Rgb(rgb) => text(&hex(rgb)),
    };
    let number = |value: Option<f64>| value.map(SpreadsheetValue::Number);
    let marker = |style: &MarkerStyleOptions| {
        vec![
            ("marker", style.marker.and_then(|code| text(code.as_str()))),
            ("s", number(style.s)),
            ("facecolors", paint(style.facecolors)),
            ("edgecolors", paint(style.edgecolors)),
            ("linewidths", number(style.linewidths)),
            ("alpha", number(style.alpha)),
        ]
    };
    let line = |style: &LineStyleOptions| {
        vec![
            ("color", color(style.color)),
            ("linewidth", number(style.linewidth)),
            (
                "linestyle",
                style.linestyle.and_then(|code| text(code.as_str())),
            ),
            ("alpha", number(style.alpha)),
        ]
    };
    let mut rows: Vec<(&'static str, Option<CellValue>)> = Vec::new();
    if let Some(options) = config.projection_sampling.options.as_object()
        && !options.is_empty()
    {
        rows.push((
            "sampling_options",
            Some(literal_cell(&sampling_options_cell(options)?)?),
        ));
    }
    let styles = [
        ("plot_options_valid", marker(&display.plot_options_valid)),
        ("plot_options_bad", marker(&display.plot_options_bad)),
        (
            "plot_options_physically_infeasible",
            marker(&display.plot_options_physically_infeasible),
        ),
        (
            "plot_options_intervals",
            line(&display.plot_options_intervals),
        ),
        ("plot_options_box", line(&display.plot_options_box)),
        (
            "axis_labels_options",
            vec![
                ("fontsize", number(display.axis_labels_options.fontsize)),
                ("color", color(display.axis_labels_options.color)),
            ],
        ),
        (
            "legend_options",
            vec![("fontsize", number(display.legend_options.fontsize))],
        ),
    ];
    for (name, keys) in styles {
        rows.push((name, style_cell(keys)?));
    }
    rows.push((
        "draggable_lines_color",
        display
            .draggable_lines_color
            .map(|rgb| CellValue::Text(hex(rgb))),
    ));
    rows.push((
        "draggable_line_options",
        style_cell(line(&display.draggable_line_options))?,
    ));
    rows.push((
        "patch_relative_width",
        display.patch_relative_width.map(CellValue::Number),
    ));
    rows.push(("patch_alpha", display.patch_alpha.map(CellValue::Number)));
    rows.push((
        "patch_options",
        style_cell(vec![
            ("facecolor", paint(display.patch_options.facecolor)),
            ("edgecolor", paint(display.patch_options.edgecolor)),
            ("linewidth", number(display.patch_options.linewidth)),
        ])?,
    ));
    if !config.physical_quantities.is_empty() {
        let lower: Vec<f64> = config.physical_quantities.iter().map(|q| q.lower).collect();
        let upper: Vec<f64> = config.physical_quantities.iter().map(|q| q.upper).collect();
        for (name, values) in [("physical_lower", lower), ("physical_upper", upper)] {
            let value = if values.iter().all(|value| *value == values[0]) {
                SpreadsheetValue::Number(values[0])
            } else {
                SpreadsheetValue::Matrix(
                    ndarray::Array2::from_shape_vec((1, values.len()), values)
                        .map_err(|error| invalid(error.to_string()))?,
                )
            };
            rows.push((name, Some(literal_cell(&value)?)));
        }
    }
    Ok(rows
        .into_iter()
        .filter_map(|(name, value)| value.map(|value| (name, value)))
        .collect())
}

/// Return the text cell of a one-row name-value cell of the set keys, such as `{'marker','D','s',25}`, or `None`
/// when no key is set, so the record has its default.
fn style_cell(keys: Vec<(&str, Option<SpreadsheetValue>)>) -> Result<Option<CellValue>> {
    let entries: Vec<SpreadsheetValue> = keys
        .into_iter()
        .filter_map(|(key, value)| value.map(|value| [SpreadsheetValue::Text(key.into()), value]))
        .flatten()
        .collect();
    if entries.is_empty() {
        return Ok(None);
    }
    literal_cell(&SpreadsheetValue::Cells(vec![entries])).map(Some)
}

/// Return a text cell that holds `value` in the shared spreadsheet literal grammar.
fn literal_cell(value: &SpreadsheetValue) -> Result<CellValue> {
    Ok(CellValue::Text(
        format_spreadsheet_value(value, &LiteralLimits::default()).map_err(core_input)?,
    ))
}

/// Return the `sampling_options` cell of a JSON options object: one row of alternating names and values, in key
/// order.
///
/// A JSON number gives a number, a string a quoted text, a Boolean `true` or `false`, `null` the empty matrix `[]`,
/// and a nonempty array of numbers a one-row matrix. Errors: `InvalidInput` that names the key when a value has no
/// spreadsheet literal that reads back to the same JSON value under the reader rule of `sampling_options`: an
/// object, an empty array, an array that holds a non-number, a whole float such as `2.0` (it reads back as the
/// integer 2), or an integer above 2^53 in magnitude (it reads back as a float).
fn sampling_options_cell(
    options: &serde_json::Map<String, serde_json::Value>,
) -> Result<SpreadsheetValue> {
    use serde_json::Value;
    let mut row = Vec::with_capacity(2 * options.len());
    for (key, value) in options {
        let literal = match value {
            Value::Number(number) => number.as_f64().map(SpreadsheetValue::Number),
            Value::String(text) => Some(SpreadsheetValue::Text(text.clone())),
            Value::Bool(flag) => Some(SpreadsheetValue::Bool(*flag)),
            Value::Null => Some(SpreadsheetValue::Matrix(ndarray::Array2::zeros((0, 0)))),
            Value::Array(items) if !items.is_empty() => items
                .iter()
                .map(Value::as_f64)
                .collect::<Option<Vec<_>>>()
                .and_then(|entries| {
                    ndarray::Array2::from_shape_vec((1, entries.len()), entries).ok()
                })
                .map(SpreadsheetValue::Matrix),
            _ => None,
        };
        // The reader rule decides what a written value means, so the check reads the formatted value back.
        let reads_back = literal
            .as_ref()
            .map(|literal| -> Result<bool> {
                let text = format_spreadsheet_value(literal, &LiteralLimits::default())
                    .map_err(core_input)?;
                let parsed =
                    parse_batch_option(&text, &BatchTableOptions::default()).map_err(core_input)?;
                Ok(sampler_json(&parsed).is_ok_and(|back| back == *value))
            })
            .transpose()?
            .unwrap_or(false);
        let Some(literal) = literal.filter(|_| reads_back) else {
            return Err(invalid(format!(
                "sampling_options key '{key}' holds {value}, which has no spreadsheet literal that reads back to the same JSON value"
            )));
        };
        row.push(SpreadsheetValue::Text(key.clone()));
        row.push(literal);
    }
    Ok(SpreadsheetValue::Cells(vec![row]))
}

/// Read exact named columns from a stored sheet. Design coordinates are finite and direct measures exclude NaN.
/// Missing values fail. Other columns are ignored. Duplicate rows retain their original order.
fn samples_from_sheet(
    sheet: &Sheet,
    config: &XRayConfig,
    physical: &[String],
) -> Result<crate::XRaySampleData> {
    let requested: Vec<&str> = config
        .variables
        .iter()
        .map(|item| item.name.as_str())
        .chain(config.quantities.iter().map(|item| item.name.as_str()))
        .chain(physical.iter().map(String::as_str))
        .collect();
    if requested.iter().copied().collect::<BTreeSet<_>>().len() != requested.len() {
        return Err(invalid(
            "Stored Samples design and measure names must be distinct",
        ));
    }
    let header = sheet
        .rows
        .first()
        .ok_or_else(|| invalid("Stored Samples has no header"))?;
    let mut columns = BTreeMap::new();
    for (index, cell) in header.iter().enumerate() {
        let name = cell_text(cell)?;
        if !name.is_empty() && columns.insert(name, index).is_some() {
            return Err(invalid("Stored Samples has repeated column names"));
        }
    }
    let indices = requested
        .iter()
        .map(|name| {
            columns
                .get(*name)
                .copied()
                .ok_or_else(|| invalid(format!("Stored Samples is missing column {name}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let rows: Vec<&Vec<CellValue>> = sheet
        .rows
        .iter()
        .skip(1)
        .filter(|row| row.iter().any(|cell| !blank(cell)))
        .collect();
    let values = rows
        .iter()
        .enumerate()
        .flat_map(|(row_index, row)| {
            indices.iter().zip(&requested).map(move |(column, name)| {
                // A value that is not given, such as a blank cell or `nan`, is a missing measure.
                sheet_number(row.get(*column).unwrap_or(&CellValue::Empty))
                    .and_then(|value| value.ok_or_else(|| invalid("the value is missing")))
                    .map_err(|error| {
                        with_context(
                            &format!("Stored Samples row {}, column {name}", row_index + 2),
                            error,
                        )
                    })
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let all = ndarray::Array2::from_shape_vec((rows.len(), requested.len()), values)
        .map_err(|error| invalid(error.to_string()))?;
    let designs: Vec<usize> = (0..config.variables.len()).collect();
    let performance: Vec<usize> =
        (config.variables.len()..config.variables.len() + config.quantities.len()).collect();
    let physical: Vec<usize> =
        (config.variables.len() + config.quantities.len()..requested.len()).collect();
    crate::XRaySampleData::new(
        all.select(ndarray::Axis(1), &designs).view(),
        all.select(ndarray::Axis(1), &performance).view(),
        Some(all.select(ndarray::Axis(1), &physical).view()),
        config
            .variables
            .iter()
            .map(|item| item.name.clone())
            .collect(),
        config
            .quantities
            .iter()
            .map(|item| item.name.clone())
            .collect(),
    )
}

/// Write the [`configuration_workbook`] of `config` as a new XLSX file.
///
/// # Errors
///
/// [`XRayError::Io`] when `path` already exists, so the writer never overwrites a file. The errors of
/// [`configuration_workbook`], and [`XRayError::Core`] when the XLSX write fails or breaks a bound of `limits`.
pub fn write_xray_workbook(
    path: impl AsRef<Path>,
    config: &XRayConfig,
    limits: &WorkbookLimits,
) -> Result<()> {
    let path = path.as_ref();
    if path.exists() {
        return Err(XRayError::Io("workbook destination already exists".into()));
    }
    Ok(write_xlsx(path, &configuration_workbook(config)?, limits)?)
}

/// A normalized table view over nonblank workbook rows, retaining original cell values.
struct Table<'a> {
    sheet: &'a Sheet,
    columns: BTreeMap<String, usize>,
    rows: Vec<&'a Vec<CellValue>>,
    /// The zero-based sheet row of each entry of `rows`.
    sheet_rows: Vec<usize>,
}
impl<'a> Table<'a> {
    /// Require one named sheet, unique normalized headers, and the complete shared column schema.
    fn new(data: &'a WorkbookData, name: &str, required: &[&str]) -> Result<Self> {
        let sheet = data
            .sheets
            .iter()
            .find(|x| x.name == name)
            .ok_or_else(|| invalid(format!("missing worksheet: {name}")))?;
        let header = sheet
            .rows
            .first()
            .ok_or_else(|| invalid(format!("worksheet {name} has no header")))?;
        let mut columns = BTreeMap::new();
        for (i, cell) in header.iter().enumerate() {
            let key = normalize(&cell_text(cell)?);
            if !key.is_empty() && columns.insert(key, i).is_some() {
                return Err(invalid(format!(
                    "worksheet {name} has repeated normalized headers"
                )));
            }
        }
        if required
            .iter()
            .any(|name| !columns.contains_key(&normalize(name)))
        {
            return Err(invalid(format!(
                "worksheet {name} is missing required columns"
            )));
        }
        let (sheet_rows, rows) = sheet
            .rows
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, r)| r.iter().any(|x| !blank(x)))
            .unzip();
        Ok(Self {
            sheet,
            columns,
            rows,
            sheet_rows,
        })
    }
    /// Return a required column cell; a missing tail cell remains empty.
    fn cell<'b>(&self, row: &'b [CellValue], name: &str) -> &'b CellValue {
        row.get(self.columns[&normalize(name)])
            .unwrap_or(&CellValue::Empty)
    }
    /// Return an optional column cell if declared and populated.
    fn optional<'b>(&self, row: &'b [CellValue], name: &str) -> Option<&'b CellValue> {
        self.columns
            .get(&normalize(name))
            .and_then(|&i| row.get(i))
            .filter(|x| !blank(x))
    }
    /// Convert a named text field without evaluating formulas or source text.
    fn text(&self, row: &[CellValue], name: &str) -> Result<String> {
        cell_text(self.cell(row, name))
            .map_err(|e| with_context(&format!("{} / {name}", self.sheet.name), e))
    }
    /// Parse one numeric field with `sheet_number`. Return `None` when the value is not given.
    fn given_number(&self, row: &[CellValue], name: &str) -> Result<Option<f64>> {
        sheet_number(self.cell(row, name))
            .map_err(|e| with_context(&format!("{} / {name}", self.sheet.name), e))
    }
    /// Parse one numeric field. A value that is not given takes `default`, and fails without one.
    fn number(&self, row: &[CellValue], name: &str, default: Option<f64>) -> Result<f64> {
        match self.given_number(row, name)? {
            Some(value) => Ok(value),
            None => default
                .ok_or_else(|| invalid(format!("{} / {name} requires a number", self.sheet.name))),
        }
    }
}
/// Normalize shared workbook headers and option descriptions to lowercase ASCII letters and digits.
fn normalize(text: &str) -> String {
    text.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|x| x.to_ascii_lowercase())
        .collect()
}
/// Report whether a workbook cell is absent or contains only whitespace text.
fn blank(cell: &CellValue) -> bool {
    matches!(cell, CellValue::Empty) || matches!(cell,CellValue::Text(s) if s.trim().is_empty())
}
/// Read text and numeric cells without hiding workbook errors or date types.
fn cell_text(cell: &CellValue) -> Result<String> {
    match cell {
        CellValue::Empty => Ok(String::new()),
        CellValue::Text(x) => Ok(x.clone()),
        CellValue::Number(x) => Ok(x.to_string()),
        CellValue::Bool(x) => Ok(x.to_string()),
        CellValue::Error(x) => Err(invalid(format!("workbook cell error: {x}"))),
        CellValue::DateTime(_) => Err(invalid("date cells are not X-Ray scalar values")),
    }
}
/// Read the number of a numeric sheet cell: a bound, a parameter value, a critical value, or a Stored Samples cell.
///
/// Return `None` when the value is not given: a blank cell, white-space text, or the text token `nan`
/// in any ASCII letter case, with an optional sign. A numeric cell gives its value. A numeric NaN cell fails,
/// because only a formula cache or a crafted file can produce one. Boolean, error, and date cells fail.
/// Text is trimmed, each comma becomes a period, and the result must be one number token of the shared literal grammar:
/// an optional sign, ASCII digits with an optional decimal point, and an optional `e`, `E`, `d`, or `D` exponent,
/// or `inf` or `infinity`. A decimal that overflows to infinity fails; only `inf` or `infinity` text gives infinity.
/// Other text fails, for example `1_000`, `0x10`, or `1.000,5`. A comma is always a decimal separator.
fn sheet_number(cell: &CellValue) -> Result<Option<f64>> {
    if blank(cell) {
        return Ok(None);
    }
    match cell {
        CellValue::Empty => Ok(None),
        CellValue::Number(value) if value.is_nan() => {
            Err(invalid("a numeric NaN cell is not a workbook number"))
        }
        CellValue::Number(value) => Ok(Some(*value)),
        CellValue::Text(text) => {
            let token = text.trim().replace(',', ".");
            let value =
                number_token(&token).ok_or_else(|| invalid(format!("'{text}' is not a number")))?;
            if value.is_nan() {
                return Ok(None);
            }
            let unsigned = token.strip_prefix(['+', '-']).unwrap_or(&token);
            if value.is_infinite()
                && !unsigned.eq_ignore_ascii_case("inf")
                && !unsigned.eq_ignore_ascii_case("infinity")
            {
                return Err(invalid(format!(
                    "'{text}' overflows the double-precision range"
                )));
            }
            Ok(Some(value))
        }
        CellValue::Bool(_) => Err(invalid("a Boolean cell is not a workbook number")),
        CellValue::Error(error) => Err(invalid(format!("workbook cell error: {error}"))),
        CellValue::DateTime(_) => Err(invalid("date cells are not X-Ray scalar values")),
    }
}
/// Read an optional `Active` cell with the Boolean rule of the Other Options: a Boolean, the number 0 or 1,
/// or the text `true` or `false` in any ASCII letter case, also when quoted.
fn parse_bool(cell: &CellValue) -> Result<bool> {
    literal_bool(&cell_literal(cell)?)
}
/// Parse the text of a violation color into RGB channels.
///
/// Surrounding white space is removed. The text is parsed with the shared spreadsheet literal grammar first, and a
/// malformed literal fails. A numeric matrix with three entries in one row or one column, such as `[1 0 0]` or
/// `[1;0;0]`, is the RGB triple; each entry must lie in `[0, 1]`. Every other parsed value, such as text, a number,
/// or a cell, sends the trimmed original text to `colors::color_from_text`, which applies the color text rules of
/// the module docs. So the quoted text `'red'` and the cell `{1,0,0}` fail.
/// Output: channels `round(255 * value)`. Bare and parenthesized triples, such as `0.5 0.5 0.5`, fail.
fn parse_color(text: &str) -> Result<[u8; 3]> {
    let text = text.trim();
    let channels =
        match parse_spreadsheet_value(text, &LiteralLimits::default()).map_err(core_input)? {
            SpreadsheetValue::Matrix(values)
                if values.len() == 3 && (values.nrows() == 1 || values.ncols() == 1) =>
            {
                let mut entries = values.iter().copied();
                [0; 3].map(|_| entries.next().expect("three entries"))
            }
            _ => crate::colors::color_from_text(text)?,
        };
    color_bytes(channels)
}

/// Return the channels `round(255 * value)` of red, green, and blue values. Each value must lie in `[0, 1]`.
fn color_bytes(channels: [f64; 3]) -> Result<[u8; 3]> {
    let mut result = [0; 3];
    for (channel, value) in result.iter_mut().zip(channels) {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(invalid("RGB components must lie in [0,1]"));
        }
        *channel = (value * 255.0).round() as u8;
    }
    Ok(result)
}
/// Build one workbook header row from literal text labels.
fn headers(names: &[&str]) -> Vec<CellValue> {
    names.iter().map(|x| CellValue::Text((*x).into())).collect()
}
/// Construct a contextual invalid-input failure for native workbook parsing.
fn invalid(message: impl Into<String>) -> XRayError {
    XRayError::InvalidInput(message.into())
}
