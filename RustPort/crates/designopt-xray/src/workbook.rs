//! Read the five-sheet Box X-Ray schema through the native bounded XLSX reader.
//! Native workbooks add a configuration sheet for settings absent from the shared five-sheet schema.
//! Formatting and cell-fill colors are not available through this value-only reader.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    ConfigurationSource, DesignParameter, DesignVariable, MarkerCriterion, QuantityOfInterest,
    Result, XRayConfig, XRayError, XRayResourceLimits,
};
use designopt_io::workbook::{
    CellValue, Sheet, WorkbookData, WorkbookLimits, read_xlsx, write_xlsx,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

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

/// Read a five-sheet workbook and bind it to the supplied registered Rust evaluator ID/version.
/// Match headers after removing ASCII punctuation and case. Parse decimal commas and explicit infinity text.
/// Reject unsupported nonempty computation options. Formula evaluation, fills, and Python literals are unavailable.
pub fn read_xray_workbook(
    path: impl AsRef<Path>,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
    workbook_limits: &WorkbookLimits,
) -> Result<XRayConfig> {
    let data = read_xlsx(path, workbook_limits)?;
    configuration_from_workbook(&data, evaluator_id, evaluator_version, limits)
}

/// Parse native workbook values into a validated domain, with explicit evaluator identity and resource caps.
/// Blank solution bounds use interval quartiles. Blank quantity limits disable their respective sides.
pub fn configuration_from_workbook(
    data: &WorkbookData,
    evaluator_id: &str,
    evaluator_version: &str,
    limits: &XRayResourceLimits,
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
        "Quantities of Interest",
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
    if variables.rows.len() > limits.maximum_variables
        || quantities.rows.len() > limits.maximum_quantities
        || pairs.rows.len() > limits.maximum_pairs
    {
        return Err(invalid("workbook record counts exceed X-Ray limits"));
    }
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
    for row in &quantities.rows {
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
        XRayConfig::new(vars.clone(), qs.clone(), evaluator_id)?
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
    for row in &options.rows {
        let description = options.text(row, "Description")?;
        let key = normalize(&description);
        if key.is_empty() {
            continue;
        }
        if !seen.insert(key.clone()) {
            return Err(invalid(format!("repeated workbook option: {description}")));
        }
        let value = options.cell(row, "Value");
        if blank(value) {
            continue;
        }
        match key.as_str() {
            "monitor" => config.monitor = positive_integer(value)?,
            "maximumnumberofplotsperrow" => {
                config.maximum_number_of_plots_per_row = positive_integer(value)?
            }
            "numberofsamplesperplot" | "numbersamplesperplot" | "samplesperpair" => {
                config.samples_per_pair = positive_integer(value)?
            }
            "batchsize" | "maximumevaluationbatchsize" => {
                config.batch_size = positive_integer(value)?
            }
            "markercolorscriterion" | "markercriterion" => {
                let text = cell_text(value)?
                    .trim_matches(['\'', '"'])
                    .to_ascii_lowercase();
                config.marker_criterion = match text.as_str() {
                    "worst" => MarkerCriterion::Worst,
                    "random" => MarkerCriterion::Random,
                    _ => return Err(invalid("marker criterion must be worst or random")),
                };
            }
            "retainrawmeasures" => config.retain_raw_measures = parse_bool(value)?,
            "optimizationoptions" => {
                config.optimization_options =
                    serde_json::from_str(&cell_text(value)?).map_err(|e| {
                        invalid(format!(
                            "native optimization options require a JSON object: {e}"
                        ))
                    })?
            }
            _ => {
                return Err(invalid(format!(
                    "workbook option '{description}' has no native X-Ray implementation; remove it or leave it blank"
                )));
            }
        }
    }
    config.validate()?;
    Ok(config)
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
    let options = Sheet {
        name: "Other Options".into(),
        rows: vec![
            headers(&["Description", "Value"]),
            vec![text("Monitor"), number(config.monitor as f64)],
            vec![
                text("Maximum Number Of Plots Per Row"),
                number(config.maximum_number_of_plots_per_row as f64),
            ],
            vec![
                text("number_samples_per_plot"),
                number(config.samples_per_pair as f64),
            ],
            vec![text("batch_size"), number(config.batch_size as f64)],
            vec![
                text("marker_colors_criterion"),
                text(match config.marker_criterion {
                    MarkerCriterion::Worst => "worst",
                    MarkerCriterion::Random => "random",
                }),
            ],
        ],
    };
    let native = Sheet {
        name: "Native Configuration".into(),
        rows: vec![
            headers(&["Schema", "Configuration JSON"]),
            vec![
                text("designopt-xray-v1"),
                text(&serde_json::to_string(config).map_err(|e| invalid(e.to_string()))?),
            ],
        ],
    };
    Ok(WorkbookData {
        sheets: vec![variables, parameters, quantities, pairs, options, native],
    })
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
        let rows = sheet
            .rows
            .iter()
            .skip(1)
            .filter(|r| r.iter().any(|x| !blank(x)))
            .collect();
        Ok(Self {
            sheet,
            columns,
            rows,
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
