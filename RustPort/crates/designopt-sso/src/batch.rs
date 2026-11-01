//! Run typed comparison cases with common random numbers and summarize measured results.
//!
//! Each case receives a fresh clone of one caller-supplied random-generator state.
//! Matched starts control initial sampling variation. Different algorithms can consume later draws differently.
//! Missing retained evidence stays unavailable. It is never replaced by a fabricated zero.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::components::{
    ComponentLayout, ComponentOptimizationResult, ComponentSsoOptions, ComponentTerminationReason,
    optimize_components,
};
use crate::{
    BoxOptimizationResult, BoxSsoOptions, OptimizationPhase, SsoTerminationReason, optimize_box,
};
use designopt_core::{DesignBox, DesignEvaluator, DesignOptError, Result};
use designopt_io::csv::{CsvOptions, read_csv, write_csv};
use designopt_io::literals::{LiteralLimits, SpreadsheetValue, parse_spreadsheet_value};
use designopt_io::workbook::{
    CellValue, Sheet, WorkbookData, WorkbookLimits, read_xlsx, write_xlsx,
};
use designopt_regions::{GeometryStatus, MeasureEstimate, Region};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;
use std::path::Path;

mod limits;
pub use limits::*;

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

/// Literal option values keyed by canonical Rust field names. Nested options use dotted field names.
pub type BatchConfiguration = BTreeMap<String, BatchOptionValue>;

/// Native table resource bounds and workbook selection. Limits include the header row.
#[derive(Debug, Clone)]
pub struct BatchTableOptions {
    /// CSV byte, row, column, and decoded field bounds. Rectangular records are always required.
    pub csv: CsvOptions,
    /// XLSX archive, expanded worksheet, cell, and text bounds.
    pub workbook: WorkbookLimits,
    /// Select an exact workbook sheet name. `None` uses the first sheet in workbook order.
    pub sheet: Option<String>,
    /// Shared native literal byte, nesting-depth, and scalar-element limits.
    pub literals: LiteralLimits,
}

impl Default for BatchTableOptions {
    /// Use native IO table limits, the first sheet, 32 literal levels, and 100000 scalar elements per cell.
    fn default() -> Self {
        Self {
            csv: CsvOptions::default(),
            workbook: WorkbookLimits::default(),
            sheet: None,
            literals: LiteralLimits::default(),
        }
    }
}

impl BatchTableOptions {
    /// Validate native table and literal bounds before reading or formatting any cells.
    pub fn validate(&self) -> Result<()> {
        self.csv.validate()?;
        self.workbook.validate()?;
        let _ = parse_spreadsheet_value("", &self.literals)?;
        Ok(())
    }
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

/// Read literal batch configurations from native CSV or XLSX/XLSM tables.
/// Require unique exact `ID` and `ReferenceID` headers. Trim IDs and retain source-row order.
/// Workbook selection is explicit or uses the first sheet. Readers never evaluate formulas or launch external programs.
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
        "csv" => {
            let file = std::fs::File::open(path)
                .map_err(|error| DesignOptError::Io(format!("open batch CSV: {error}")))?;
            let csv = CsvOptions {
                rectangular: true,
                ..options.csv.clone()
            };
            read_csv(file, &csv)?
                .into_iter()
                .map(|row| row.into_iter().map(CellValue::Text).collect())
                .collect::<Vec<Vec<CellValue>>>()
        }
        "xlsx" | "xlsm" => {
            let workbook = read_xlsx(path, &options.workbook)?;
            let sheet = match &options.sheet {
                Some(name) => workbook
                    .sheets
                    .into_iter()
                    .find(|sheet| &sheet.name == name),
                None => workbook.sheets.into_iter().next(),
            };
            sheet
                .ok_or_else(|| {
                    DesignOptError::InvalidInput("batch workbook has no selected sheet".into())
                })?
                .rows
        }
        _ => {
            return Err(DesignOptError::InvalidInput(
                "batch tables require CSV, XLSX, or XLSM input".into(),
            ));
        }
    };
    batch_cases_from_rows(&rows, options)
}

/// Convert a bounded literal cell grid into configurations. Missing workbook tail cells inherit fixed options.
fn batch_cases_from_rows(
    rows: &[Vec<CellValue>],
    options: &BatchTableOptions,
) -> Result<Vec<BatchCase<BatchConfiguration>>> {
    let first = rows.first().ok_or_else(|| {
        DesignOptError::InvalidInput("batch table requires ID and ReferenceID headers".into())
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
        .position(|name| name == "ID")
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "batch table requires exact ID and ReferenceID columns".into(),
            )
        })?;
    let reference_column = headers
        .iter()
        .position(|name| name == "ReferenceID")
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "batch table requires exact ID and ReferenceID columns".into(),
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
/// Vectors flatten one-row or one-column matrices. Text `none` explicitly clears an optional field.
fn batch_json_value(value: &BatchOptionValue) -> Result<serde_json::Value> {
    use serde_json::{Number, Value};
    Ok(match value {
        BatchOptionValue::Blank => Value::Null,
        BatchOptionValue::Boolean(value) => Value::Bool(*value),
        BatchOptionValue::Text(text) if text == "none" => Value::Null,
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

/// Decode one literal into an existing typed field. Invalid types remain configuration errors.
fn decode_batch_option<T: serde::de::DeserializeOwned>(value: &BatchOptionValue) -> Result<T> {
    serde_json::from_value(batch_json_value(value)?).map_err(|error| {
        DesignOptError::InvalidInput(format!("invalid batch option value: {error}"))
    })
}

/// Read a numeric vector in row or column order. A scalar is a one-element vector.
fn batch_numeric_vector(value: &BatchOptionValue) -> Result<Vec<f64>> {
    match value {
        BatchOptionValue::Number(value) if value.is_finite() => Ok(vec![*value]),
        BatchOptionValue::Matrix(values)
            if values.is_empty() || values.nrows() == 1 || values.ncols() == 1 =>
        {
            if values.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::InvalidInput(
                    "batch numerical vector must be finite".into(),
                ));
            }
            Ok(values.iter().copied().collect())
        }
        _ => Err(DesignOptError::InvalidInput(
            "batch option requires a finite numeric vector".into(),
        )),
    }
}

/// Apply a canonical field or dotted nested field to the maintained box option record.
/// Unknown fields reject. Policy strings use their Serde names, such as `Full`, `Omega2`, and `Never`.
fn apply_box_batch_option(
    options: &mut BoxSsoOptions,
    name: &str,
    value: &BatchOptionValue,
) -> Result<()> {
    let mut record = serde_json::to_value(&*options).map_err(|error| {
        DesignOptError::InvalidInput(format!("serialize box batch options: {error}"))
    })?;
    let mut field = &mut record;
    for part in name.split('.') {
        field = field
            .as_object_mut()
            .and_then(|record| record.get_mut(part))
            .ok_or_else(|| {
                DesignOptError::InvalidInput(format!("unknown box batch option '{name}'"))
            })?;
    }
    *field = if matches!(name, "performance_weights" | "physical_weights")
        && !matches!(value, BatchOptionValue::Text(text) if text == "none")
    {
        serde_json::to_value(ndarray::Array1::from_vec(batch_numeric_vector(value)?)).map_err(
            |error| DesignOptError::InvalidInput(format!("encode ranking weights: {error}")),
        )?
    } else {
        batch_json_value(value)?
    };
    *options = serde_json::from_value(record).map_err(|error| {
        DesignOptError::InvalidInput(format!("invalid box batch option '{name}': {error}"))
    })?;
    Ok(())
}

/// Prepare native box options from table configurations and a caller's fixed defaults.
/// Nonblank case values override `fixed`; blank cells inherit it. Validate every case before returning any run-ready records.
/// Canonical headers match Rust fields. Nested controls use dots, such as `trimming.slack`.
pub fn prepare_box_batch_cases(
    cases: &[BatchCase<BatchConfiguration>],
    fixed: &BoxSsoOptions,
) -> Result<Vec<BatchCase<BoxSsoOptions>>> {
    prepare_batch_cases(
        cases,
        fixed,
        apply_box_batch_option,
        BoxSsoOptions::validate,
    )
}

/// Select a finite policy enum from its existing serialized names, without historical option aliases.
fn batch_enum<T: Serialize + Copy>(value: &BatchOptionValue, choices: &[T]) -> Result<T> {
    let supplied = batch_json_value(value)?;
    for &choice in choices {
        if serde_json::to_value(choice).is_ok_and(|expected| supplied == expected) {
            return Ok(choice);
        }
    }
    Err(DesignOptError::InvalidInput(
        "batch policy value is not a supported canonical enum name".into(),
    ))
}

/// Read a component count schedule from a finite nonnegative scalar or nonempty integer vector.
fn batch_count_schedule(
    value: &BatchOptionValue,
) -> Result<Option<crate::components::ComponentCountSchedule>> {
    use crate::components::ComponentCountSchedule;
    if matches!(value, BatchOptionValue::Text(text) if text == "none") {
        return Ok(None);
    }
    Ok(Some(match value {
        BatchOptionValue::Number(_) => ComponentCountSchedule::Fixed(decode_batch_option(value)?),
        _ => ComponentCountSchedule::Values(decode_batch_option(value)?),
    }))
}

/// Assign ordinary typed component fields. Distinct geometry policies remain explicit below.
macro_rules! assign_component_batch_fields {
    ($options:ident, $name:ident, $value:ident, $( $label:literal => $($field:ident).+ ),+ $(,)?) => {
        $(if $name == $label { $options.$($field).+ = decode_batch_option($value)?; return Ok(()); })+
    };
}

/// Apply canonical component fields and nested sampler/trimmer/measure controls.
/// Algorithms held in closures use `prepare_batch_cases` instead. Input text never resolves executable functions.
fn apply_component_batch_option(
    options: &mut ComponentSsoOptions,
    name: &str,
    value: &BatchOptionValue,
) -> Result<()> {
    use crate::components::{ComponentCutRanking, ComponentShapeType};
    use designopt_regions::{CornerSearch, ReferenceDesigns};
    assign_component_batch_fields!(options, name, value,
        "number_samples" => number_samples,
        "maximum_iterations" => maximum_iterations,
        "maximum_exploration_iterations" => maximum_exploration_iterations,
        "maximum_consolidation_iterations" => maximum_consolidation_iterations,
        "maximum_function_evaluations" => maximum_function_evaluations,
        "maximum_exploration_evaluations" => maximum_exploration_evaluations,
        "maximum_consolidation_evaluations" => maximum_consolidation_evaluations,
        "fixed_exploration_iterations" => fixed_exploration_iterations,
        "fixed_consolidation_iterations" => fixed_consolidation_iterations,
        "consolidation_purity" => consolidation_purity,
        "exploration_purity" => exploration_purity,
        "exploration_geometry_tolerance" => exploration_geometry_tolerance,
        "do_not_adapt_on_full_purity" => do_not_adapt_on_full_purity,
        "minimum_purity_for_adaptation" => minimum_purity_for_adaptation,
        "maximum_purity_for_adaptation" => maximum_purity_for_adaptation,
        "minimum_growth_factor" => minimum_growth_factor,
        "maximum_growth_factor" => maximum_growth_factor,
        "growth_adaptation" => growth_adaptation,
        "apply_leanness" => apply_leanness,
        "use_padding" => use_padding,
        "minimum_padding" => minimum_padding,
        "maximum_padding" => maximum_padding,
        "shape_samples_useful_exploration" => shape_samples_useful_exploration,
        "shape_samples_useful_consolidation" => shape_samples_useful_consolidation,
        "reuse_previous_samples" => reuse_previous_samples,
        "retain_padding_samples" => retain_padding_samples,
        "retain_shape_samples" => retain_shape_samples,
        "retain_trimming_samples" => retain_trimming_samples,
        "requirement_space" => requirement_space,
        "growth_rate" => growth_rate,
        "adaptive_growth" => adaptive_growth,
        "minimum_growth_rate" => minimum_growth_rate,
        "maximum_growth_rate" => maximum_growth_rate,
        "target_accepted_fraction" => target_accepted_fraction,
        "minimum_purity_reset" => minimum_purity_reset,
        "retain_iterations" => retain_iterations,
        "retain_samples" => retain_samples,
        "retain_evaluations" => retain_evaluations,
        "retain_regions" => retain_regions,
        "retain_trimming" => retain_trimming,
        "sampling.maximum_proposals" => sampling.maximum_proposals,
        "sampling.maximum_batches" => sampling.maximum_batches,
        "sampling.batch_size" => sampling.batch_size,
        "sampling.maximum_padding" => sampling.maximum_padding,
        "sampling.retain_history" => sampling.retain_history,
        "trimming.passes" => trimming.passes,
        "trimming.order" => trimming.order,
        "trimming.maximum_passes" => trimming.maximum_passes,
        "trimming.retain_diagnostics" => trimming.retain_diagnostics,
        "trimming.geometry_work.maximum_facets" => trimming.geometry_work.maximum_facets,
        "trimming.geometry_work.maximum_cells" => trimming.geometry_work.maximum_cells,
        "trimming.measure.number_samples" => trimming.measure.number_samples,
        "trimming.measure.seed" => trimming.measure.seed,
        "trimming.measure.maximum_evaluations" => trimming.measure.maximum_evaluations,
        "trimming.measure.prefer_exact" => trimming.measure.prefer_exact,
        "trimming.planar.trimming_slack" => trimming.planar.trimming_slack,
        "trimming.planar.consider_only_keep_in_slack" => trimming.planar.consider_only_keep_in_slack,
        "trimming.planar.normalize_variables" => trimming.planar.normalize_variables,
        "trimming.planar.tolerance" => trimming.planar.tolerance,
        "trimming.planar.maximum_candidates" => trimming.planar.maximum_candidates,
        "trimming.corner.trimming_slack" => trimming.corner.trimming_slack,
        "trimming.corner.consider_only_keep_in_slack" => trimming.corner.consider_only_keep_in_slack,
        "trimming.corner.normalize_variables" => trimming.corner.normalize_variables,
        "trimming.corner.maximum_candidates" => trimming.corner.maximum_candidates,
    );
    match name {
        "trimming.planar.reference_designs" => {
            options.trimming.planar.reference_designs = batch_enum(
                value,
                &[
                    ReferenceDesigns::All,
                    ReferenceDesigns::Keep,
                    ReferenceDesigns::Boundary,
                    ReferenceDesigns::Center,
                ],
            )?
        }
        "trimming.corner.corners_to_test" => {
            options.trimming.corner.corners_to_test =
                batch_enum(value, &[CornerSearch::All, CornerSearch::Away])?
        }
        "sample_schedule" => options.sample_schedule = batch_count_schedule(value)?,
        "exploration_samples" => options.exploration_samples = batch_count_schedule(value)?,
        "consolidation_samples" => options.consolidation_samples = batch_count_schedule(value)?,
        "minimum_padding_schedule" => {
            options.minimum_padding_schedule = batch_count_schedule(value)?
        }
        "maximum_padding_schedule" => {
            options.maximum_padding_schedule = batch_count_schedule(value)?
        }
        "performance_weights" | "physical_weights" => {
            let weights = if matches!(value, BatchOptionValue::Text(text) if text == "none") {
                None
            } else {
                Some(ndarray::Array1::from_vec(batch_numeric_vector(value)?))
            };
            if name == "performance_weights" {
                options.performance_weights = weights;
            } else {
                options.physical_weights = weights;
            }
        }
        "performance_scoring" | "physical_scoring" => {
            let policy = serde_json::from_value(batch_json_value(value)?).map_err(|error| {
                DesignOptError::InvalidInput(format!(
                    "invalid component batch option '{name}': {error}"
                ))
            })?;
            if name == "performance_scoring" {
                options.performance_scoring = policy;
            } else {
                options.physical_scoring = policy;
            }
        }
        "trimming.ranking" => {
            options.trimming.ranking = batch_enum(
                value,
                &[
                    ComponentCutRanking::SampleCounts,
                    ComponentCutRanking::ViableThenMeasure,
                ],
            )?
        }
        "shape_exploration" | "shape_consolidation" => {
            let shape = if matches!(value, BatchOptionValue::Text(text) if text == "none") {
                None
            } else {
                Some(batch_enum(
                    value,
                    &[ComponentShapeType::Simple, ComponentShapeType::Advanced],
                )?)
            };
            if name == "shape_exploration" {
                options.shape_exploration = shape;
            } else {
                options.shape_consolidation = shape;
            }
        }
        _ => {
            return Err(DesignOptError::InvalidInput(format!(
                "unknown component batch option '{name}'"
            )));
        }
    }
    Ok(())
}

/// Prepare native component options, preserving defaults, explicit phase allocations, and typed measurement policies.
/// Blank cells inherit `fixed`. Canonical names match fields; nested sampler/trimmer fields use dotted paths.
/// Scalar or vector schedules retain their fixed or repeat-last behavior. Every completed options record is validated.
pub fn prepare_component_batch_cases(
    cases: &[BatchCase<BatchConfiguration>],
    fixed: &ComponentSsoOptions,
) -> Result<Vec<BatchCase<ComponentSsoOptions>>> {
    prepare_batch_cases(
        cases,
        fixed,
        apply_component_batch_option,
        ComponentSsoOptions::validate,
    )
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
/// Write literal batch configurations as native CSV or XLSX tables with exact ID/ReferenceID columns.
/// Use the union of option names in sorted order. Missing options write blank inheritance cells.
/// XLSX uses `options.sheet` or `Batch`. Output limits are checked by the native IO writer.
pub fn write_batch_cases(
    path: impl AsRef<Path>,
    cases: &[BatchCase<BatchConfiguration>],
    options: &BatchTableOptions,
) -> Result<()> {
    options.validate()?;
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
        .any(|name| name == "ID" || name == "ReferenceID" || name.trim().is_empty())
    {
        return Err(DesignOptError::InvalidInput(
            "batch option names must be nonblank and distinct from ID/ReferenceID".into(),
        ));
    }
    let mut rows = vec![vec!["ID".to_owned(), "ReferenceID".to_owned()]];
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
    // Case identifiers compare without letter case, so `A` and `a` are one identifier.
    let mut identifiers = BTreeSet::new();
    for case in cases {
        if case.id.trim().is_empty() || !identifiers.insert(case.id.to_lowercase()) {
            return Err(DesignOptError::InvalidInput(
                "batch case IDs must be nonblank and unique without letter case".into(),
            ));
        }
        validate_options(&case.options).map_err(|error| annotate_case(error, &case.id))?;
    }
    for case in cases {
        if case
            .reference_id
            .as_ref()
            .is_some_and(|reference| !identifiers.contains(&reference.to_lowercase()))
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
    /// Expose the underlying DesignOpt error for typed downstream diagnostics.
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
        let mut rng = self.baseline.clone();
        Some(match (self.runner)(case, &mut rng) {
            Ok(result) => Ok(BatchRun {
                case: case.clone(),
                result,
            }),
            Err(source) => {
                self.failed = true;
                Err(BatchFailure {
                    case_id: case.id.clone(),
                    source,
                })
            }
        })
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

/// One retained iteration's scientific summary. Counts describe evaluated samples only.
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
    /// Jointly acceptable and useful count before trimming.
    pub joint_count: usize,
    /// Configured measure before trimming.
    pub measure_before_trim: f64,
    /// Configured measure after trimming.
    pub measure_after_trim: f64,
    /// Cumulative recorded iteration wall time in seconds.
    pub cumulative_seconds: f64,
    /// A rollback leaves the previous candidate unchanged.
    pub rolled_back: bool,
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
    /// Final ambient box volume. Finite zero can describe fixed coordinates.
    pub final_box_volume: f64,
    /// Final volume divided by domain volume; unavailable for zero-volume domains.
    pub normalized_box_volume: Option<f64>,
    /// Full run wall time in seconds.
    pub elapsed_seconds: f64,
    /// Aligned retained iteration metrics. `None` means that history was disabled.
    pub history: Option<Vec<BoxIterationMetrics>>,
}

/// Convert a native box result into truthful scalar totals and optional iteration summaries.
/// Preserve sampled pre-trim purity as pre-trim evidence. It is not a final-region certificate.
/// Normalize geometric volume only. Custom configured measures can have unrelated units.
pub fn postprocess_box(result: &BoxOptimizationResult) -> Result<BoxRunMetrics> {
    let volume = result.candidate_box.volume();
    let domain_volume = result.design_space.volume();
    if !volume.is_finite()
        || !domain_volume.is_finite()
        || (volume == 0.0
            && result
                .candidate_box
                .lengths()
                .iter()
                .all(|width| *width > 0.0))
        || (domain_volume == 0.0
            && result
                .design_space
                .lengths()
                .iter()
                .all(|width| *width > 0.0))
    {
        return Err(DesignOptError::Numerical(
            "batch box volumes must be representable without overflow or positive-volume underflow"
                .into(),
        ));
    }
    let history = if result.options.retain_history {
        let mut evaluations = 0_usize;
        let mut seconds = 0.0;
        let mut metrics = Vec::new();
        for record in &result.iterations {
            evaluations = evaluations
                .checked_add(record.number_samples)
                .ok_or_else(|| {
                    DesignOptError::Numerical("batch evaluation total overflow".into())
                })?;
            seconds += record.timings.total;
            metrics.push(BoxIterationMetrics {
                phase: record.phase,
                iteration: record.iteration,
                evaluations: record.number_samples,
                cumulative_evaluations: evaluations,
                purity_before_trim: record.purity,
                joint_count: record.number_joint,
                measure_before_trim: record.measure_before,
                measure_after_trim: record.measure_after,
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
        final_box_volume: volume,
        normalized_box_volume: (domain_volume > 0.0).then(|| volume / domain_volume),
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
/// The returned value iterates the runs and holds the limit diagnostics.
pub fn iter_batch_box<'a, E: DesignEvaluator + ?Sized, R: Rng + Clone + 'a>(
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
            let result = (|| {
                let mut rng = baseline.clone();
                let result = optimize_box(evaluator, initial, domain, &executed_options, &mut rng)?;
                let metrics = postprocess_box(&result)?;
                Ok(BatchBoxRun {
                    solution_space: result.candidate_box.clone(),
                    metrics,
                    optimization_result: retain_optimization_results.then_some(result),
                    executed_options,
                })
            })();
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

/// Scientific summaries for one retained component iteration.
#[derive(Debug, Clone, Serialize)]
pub struct ComponentIterationMetrics {
    /// Exploration or consolidation phase.
    pub phase: OptimizationPhase,
    /// One-based iteration number within the phase.
    pub iteration: usize,
    /// Model rows actually evaluated during this iteration.
    pub evaluations: usize,
    /// Sampled acceptable fraction before trimming.
    pub purity_before_trim: f64,
    /// Per-component pre-trim geometric measures with their original estimation uncertainty.
    pub measures_before: Vec<MeasureEstimate>,
    /// Per-component accepted post-trim measures with their original estimation uncertainty.
    pub measures_after: Vec<MeasureEstimate>,
    /// Actual component-membership proposal rows used by the sampler.
    pub sampler_proposals: usize,
    /// Recorded wall time in seconds.
    pub elapsed_seconds: f64,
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
    /// Total elapsed run wall time in seconds.
    pub elapsed_seconds: f64,
    /// Optional retained iteration summaries. `None` means that iteration retention was disabled.
    pub history: Option<Vec<ComponentIterationMetrics>>,
}

/// Summarize a native component result without replacing estimated measures by exact-volume claims.
/// Scalar counts remain available without retained iterations. Preserve every final measurement diagnostic.
/// Preserve an unavailable final measure as `None`, together with the original termination and geometry status.
pub fn postprocess_components(result: &ComponentOptimizationResult) -> Result<ComponentRunMetrics> {
    if result
        .final_measure
        .is_some_and(|value| !value.is_finite() || value < 0.0)
    {
        return Err(DesignOptError::Numerical(
            "batch component measure must be finite and nonnegative".into(),
        ));
    }
    let history = result.options.retain_iterations.then(|| {
        result
            .iterations
            .iter()
            .map(|record| ComponentIterationMetrics {
                phase: record.phase,
                iteration: record.iteration,
                evaluations: record.number_samples,
                purity_before_trim: record.purity,
                measures_before: record.measures_before.clone(),
                measures_after: record.measures_after.clone(),
                sampler_proposals: record.sampler_proposals,
                elapsed_seconds: record.timings.total,
                rolled_back: record.rolled_back,
            })
            .collect()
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
        final_measure: result.final_measure,
        final_component_measures: result.final_component_measures.clone(),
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
#[allow(
    clippy::too_many_arguments,
    reason = "Cases, evaluator, geometry, generator, retention, and case limits are independent public controls."
)]
pub fn iter_batch_components<'a, E: DesignEvaluator, R: Rng + Clone + 'a>(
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
            let result = (|| {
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
            })();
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
/// Pairing preserves the covariance reduction supplied by common random numbers.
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
