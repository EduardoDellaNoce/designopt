//! Read the five-sheet Box X-Ray schema and optional stored observations through the bounded XLSX reader.
//! Native workbooks add a configuration sheet for settings absent from the shared five-sheet schema.
//! A blank violation color reads the fill of its cell, because the fill is the author's data.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    ConfigurationSource, DesignParameter, DesignVariable, MarkerCriterion, ProjectionView,
    QuantityOfInterest, Result, XRayConfig, XRayError, XRayResourceLimits,
};
use designopt_io::workbook::{
    CellValue, Sheet, WorkbookData, WorkbookLimits, read_cell_fills, read_xlsx,
    read_xlsx_without_sheets, write_xlsx,
};
use designopt_sso::BoxSsoOptions;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

/// Name of the sheet that holds stored observations.
const STORED_SAMPLES_SHEET: &str = "Stored Samples";
/// Name of the sheet that holds the performance quantities and their violation colors.
const QUANTITIES_SHEET: &str = "Quantities of Interest";

/// Other Options names that this reader implements, compared exactly.
/// The first eight are shared with DesignOptPy. `batch_size` and `retain_raw_measures` are native only.
/// Any other name is an error, even with a blank value, because the reader cannot honor it.
const OTHER_OPTION_NAMES: [&str; 10] = [
    "number_samples_per_plot",
    "monitor",
    "maximum_number_of_plots_per_row",
    "marker_colors_criterion",
    "initial_view",
    "reuse_transposed_pair_samples",
    "physical_feasibility_columns",
    "optimization_options",
    "batch_size",
    "retain_raw_measures",
];

/// A workbook source with explicit compiled model identity and independent XLSX structural limits.
pub struct WorkbookSource {
    pub path: PathBuf,
    pub evaluator_id: String,
    pub evaluator_version: String,
    pub workbook_limits: WorkbookLimits,
}

impl ConfigurationSource for WorkbookSource {
    /// Read and validate a complete domain configuration without importing or running model code.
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

/// Return whether the workbook has a Stored Samples sheet, so that it needs no registered model.
pub fn has_stored_samples(data: &WorkbookData) -> bool {
    data.sheets
        .iter()
        .any(|sheet| sheet.name == STORED_SAMPLES_SHEET)
}

/// Read a workbook and bind it to a registered Rust evaluator or its Stored Samples sheet.
/// A blank evaluator ID selects stored rows. Supplying both a model ID and stored rows fails.
/// Sheet names are exact. Column headings match after removing ASCII punctuation and case.
/// Other Options names in the Description column are exact, such as `monitor` and `initial_view`.
/// An unknown or repeated name fails, even with a blank value. A blank or `[]` value keeps the default.
/// Parse decimal commas and explicit infinity text. Formula evaluation and Python literals are unavailable.
/// A blank `Color of points where violated` cell uses its cell fill, and red when it has no fill.
pub fn read_xray_workbook(
    path: impl AsRef<Path>,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
    workbook_limits: &WorkbookLimits,
) -> Result<XRayConfig> {
    let data = read_xlsx(&path, workbook_limits)?;
    let fills = read_cell_fills(&path, QUANTITIES_SHEET, workbook_limits)?;
    configuration_with_fills(&data, evaluator_id, evaluator_version, limits, None, &fills)
}

/// Read a workbook and use `sample_data` as the stored observations, without reading its Stored Samples sheet.
/// The sheet may be large or malformed, and the `physical_feasibility_columns` option is not parsed.
/// The configuration sheets must still be valid. The evaluator ID must be blank.
/// The file-level structural preflight of the XLSX reader still counts every sheet.
pub fn read_xray_workbook_with_samples(
    path: impl AsRef<Path>,
    limits: &XRayResourceLimits,
    workbook_limits: &WorkbookLimits,
    sample_data: crate::XRaySampleData,
) -> Result<XRayConfig> {
    let data = read_xlsx_without_sheets(&path, workbook_limits, &[STORED_SAMPLES_SHEET])?;
    let fills = read_cell_fills(&path, QUANTITIES_SHEET, workbook_limits)?;
    configuration_with_fills(&data, "", "", limits, Some(sample_data), &fills)
}

/// Parse native workbook values into a validated domain, with explicit evaluator identity and independently bounded input parsing.
/// Blank solution bounds use interval quartiles. Blank quantity limits disable their respective sides.
pub fn configuration_from_workbook(
    data: &WorkbookData,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
) -> Result<XRayConfig> {
    configuration_from_workbook_with_samples(data, evaluator_id, evaluator_version, limits, None)
}

/// Parse a bounded workbook value tree with optional replacement observations.
/// A blank evaluator ID selects an available stored source. A nonblank ID and stored source conflict.
/// Replacement observations ignore the Stored Samples values and their physical-column option.
/// To avoid reading a large Stored Samples sheet from a file, use `read_xray_workbook_with_samples`.
/// A value tree has no cell fills, so a blank violation color is red. `read_xray_workbook` reads the fills.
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
        let box_lower = variables.number(
            row,
            "Solution Box Lower Bound",
            Some(lower * 0.75 + upper * 0.25),
        )?;
        let box_upper = variables.number(
            row,
            "Solution Box Upper Bound",
            Some(lower * 0.25 + upper * 0.75),
        )?;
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
        let config: XRayConfig = serde_json::from_str(&cell_text(text)?)
            .map_err(|e| invalid(format!("invalid native configuration JSON: {e}")))?;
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
    config.evaluator_version = evaluator_version.into();
    config.limits = limits.clone();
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
    let mut optimization_text = None;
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
        let value = options.cell(row, "Value");
        // An empty matrix `[]` means no value, as a blank cell does.
        if blank(value) || matches!(value, CellValue::Text(text) if text.trim() == "[]") {
            continue;
        }
        match name.as_str() {
            "physical_feasibility_columns" => {
                physical_columns = Some(
                    serde_json::from_str::<Vec<String>>(&cell_text(value)?).map_err(|error| {
                        invalid(format!(
                            "physical_feasibility_columns requires a JSON list of names: {error}"
                        ))
                    })?,
                );
            }
            "monitor" => config.monitor = positive_integer(value)?,
            "maximum_number_of_plots_per_row" => {
                config.maximum_number_of_plots_per_row = positive_integer(value)?
            }
            "number_samples_per_plot" => config.samples_per_pair = positive_integer(value)?,
            "batch_size" => config.batch_size = positive_integer(value)?,
            "marker_colors_criterion" => {
                let text = cell_text(value)?
                    .trim_matches(['\'', '"'])
                    .to_ascii_lowercase();
                config.marker_criterion = match text.as_str() {
                    "worst" => MarkerCriterion::Worst,
                    "random" => MarkerCriterion::Random,
                    _ => return Err(invalid("marker criterion must be worst or random")),
                };
            }
            "retain_raw_measures" => config.retain_raw_measures = parse_bool(value)?,
            "initial_view" => {
                let text = cell_text(value)?
                    .trim_matches(['\'', '"'])
                    .to_ascii_lowercase();
                config.projection_view = match text.as_str() {
                    "normal" => ProjectionView::Normal,
                    "matrix" => ProjectionView::Matrix,
                    _ => return Err(invalid("projection view must be normal or matrix")),
                };
            }
            "reuse_transposed_pair_samples" => {
                config.reuse_samples_of_equivalent_pairs = parse_bool(value)?
            }
            "optimization_options" => optimization_text = Some(cell_text(value)?),
            _ => {
                return Err(invalid(format!(
                    "workbook option '{name}' is listed but not read; this is a reader defect"
                )));
            }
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
    if let Some(text) = optimization_text {
        config.optimization_options = None;
        config.optimization_options = Some(partial_optimization_options(&config, &text)?);
    }
    config.validate()?;
    Ok(config)
}

/// Overlay a JSON object of native option fields on the defaults of the configuration source.
/// `config` must hold no options, so that `effective_optimization_options` returns these defaults.
/// A stored source therefore keeps reduced passes and the 200-pass cap for an unset key.
/// Setting one key does not change the pass policy of the other keys.
fn partial_optimization_options(config: &XRayConfig, text: &str) -> Result<BoxSsoOptions> {
    let failure =
        |error: serde_json::Error| invalid(format!("native optimization options: {error}"));
    let partial: serde_json::Value = serde_json::from_str(text).map_err(failure)?;
    if !partial.is_object() {
        return Err(invalid("native optimization options require a JSON object"));
    }
    let mut options =
        serde_json::to_value(config.effective_optimization_options()).map_err(failure)?;
    overlay_json(&mut options, partial);
    serde_json::from_value(options).map_err(failure)
}

/// Replace the values of `base` with those of `overlay`. Nested objects merge key by key.
fn overlay_json(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(base), serde_json::Value::Object(overlay)) => {
            for (key, value) in overlay {
                overlay_json(base.entry(key).or_insert(serde_json::Value::Null), value);
            }
        }
        (base, overlay) => *base = overlay,
    }
}

/// Convert a valid configuration to shared five-sheet values plus a native configuration extension.
/// Explicit hex colors avoid dependence on spreadsheet formatting. Native settings retain their full JSON representation.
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
            vec![
                text("marker_colors_criterion"),
                text(match config.marker_criterion {
                    MarkerCriterion::Worst => "worst",
                    MarkerCriterion::Random => "random",
                }),
            ],
            vec![
                text("initial_view"),
                text(match config.projection_view {
                    ProjectionView::Normal => "normal",
                    ProjectionView::Matrix => "matrix",
                }),
            ],
            vec![
                text("reuse_transposed_pair_samples"),
                CellValue::Bool(config.reuse_samples_of_equivalent_pairs),
            ],
        ],
    };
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
        samples_per_pair: config.samples_per_pair,
        batch_size: config.batch_size,
        requirement_space: config.requirement_space,
        marker_criterion: config.marker_criterion,
        retain_raw_measures: config.retain_raw_measures,
        optimization_options: config.optimization_options.clone(),
        limits: config.limits.clone(),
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
        options.rows.push(vec![
            text("physical_feasibility_columns"),
            text(
                &serde_json::to_string(
                    &config
                        .physical_quantities
                        .iter()
                        .map(|item| &item.name)
                        .collect::<Vec<_>>(),
                )
                .map_err(|error| invalid(error.to_string()))?,
            ),
        ]);
        stored = Some(sheet);
    }
    let mut sheets = vec![variables, parameters, quantities, pairs, options, native];
    if let Some(sheet) = stored {
        sheets.push(sheet);
    }
    Ok(WorkbookData { sheets })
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
                parse_number(row.get(*column).unwrap_or(&CellValue::Empty)).map_err(|error| {
                    invalid(format!(
                        "Stored Samples row {}, column {name}: {error}",
                        row_index + 2
                    ))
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

/// Write a native X-Ray workbook to a new path. Refuse to overwrite an existing file.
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
            .map_err(|e| invalid(format!("{} / {name}: {e}", self.sheet.name)))
    }
    /// Parse one numeric field, applying its explicit blank default when provided.
    fn number(&self, row: &[CellValue], name: &str, default: Option<f64>) -> Result<f64> {
        let cell = self.cell(row, name);
        if blank(cell) {
            return default
                .ok_or_else(|| invalid(format!("{} / {name} requires a number", self.sheet.name)));
        }
        parse_number(cell)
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
/// Parse a real scalar with a decimal comma or an explicit infinity token; reject NaN.
fn parse_number(cell: &CellValue) -> Result<f64> {
    let text = cell_text(cell)?.replace(',', ".");
    let value = designopt_io::csv::parse_optional_number(&text)?
        .ok_or_else(|| invalid("numeric field is blank"))?;
    if value.is_nan() {
        Err(invalid("NaN is not a valid workbook scalar"))
    } else {
        Ok(value)
    }
}
/// Parse a positive exactly integral size without silently truncating or saturating it.
fn positive_integer(cell: &CellValue) -> Result<usize> {
    let x = parse_number(cell)?;
    if !x.is_finite() || x < 1.0 || x.fract() != 0.0 || x >= usize::MAX as f64 {
        return Err(invalid(
            "workbook count must be a positive representable integer",
        ));
    }
    Ok(x as usize)
}
/// Parse explicit Boolean cells or common literal Boolean text.
fn parse_bool(cell: &CellValue) -> Result<bool> {
    match cell {
        CellValue::Bool(x) => Ok(*x),
        _ => match cell_text(cell)?.to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err(invalid("Boolean field must be true or false")),
        },
    }
}
/// Parse explicit hex, basic named, or three-component unit-interval RGB colors.
fn parse_color(text: &str) -> Result<[u8; 3]> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix('#')
        && hex.len() == 6
        && hex.is_ascii()
    {
        return Ok([
            u8::from_str_radix(&hex[0..2], 16).map_err(|_| invalid("invalid RGB hex color"))?,
            u8::from_str_radix(&hex[2..4], 16).map_err(|_| invalid("invalid RGB hex color"))?,
            u8::from_str_radix(&hex[4..6], 16).map_err(|_| invalid("invalid RGB hex color"))?,
        ]);
    }
    match text.to_ascii_lowercase().as_str() {
        "red" | "r" => return Ok([255, 0, 0]),
        "green" | "g" => return Ok([0, 128, 0]),
        "blue" | "b" => return Ok([0, 0, 255]),
        "black" | "k" => return Ok([0, 0, 0]),
        "yellow" | "y" => return Ok([255, 255, 0]),
        "cyan" | "c" => return Ok([0, 255, 255]),
        "magenta" | "m" => return Ok([255, 0, 255]),
        _ => {}
    }
    let tokens = text
        .trim_matches(['[', ']', '(', ')'])
        .split(|x: char| x == ',' || x.is_whitespace())
        .filter(|x| !x.is_empty())
        .collect::<Vec<_>>();
    if tokens.len() != 3 {
        return Err(invalid(
            "color requires #RRGGBB, a supported name, or three RGB components",
        ));
    }
    let mut result = [0; 3];
    for (i, token) in tokens.iter().enumerate() {
        let value = token
            .parse::<f64>()
            .map_err(|_| invalid("invalid RGB component"))?;
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(invalid("RGB components must lie in [0,1]"));
        }
        result[i] = (value * 255.0).round() as u8;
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
