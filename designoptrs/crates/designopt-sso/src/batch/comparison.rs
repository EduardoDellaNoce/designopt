//! Figure-free comparison data of a batch: metric series, box measure normalization, and sensitivity selections.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    BOX_TABLE, BatchCase, BatchConfiguration, BatchOptionValue, BoxRunMetrics, COMPONENT_TABLE,
    ComponentRunMetrics, TableColumn, TableWorkflow, limits::resolved_schedule,
};
use crate::components::{ComponentCountSchedule, ComponentSsoOptions, ComponentTerminationReason};
use crate::{BoxSsoOptions, OptimizationPhase, SsoTerminationReason};
use designopt_core::{DesignOptError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

/// Figure family that the batch figure workflow draws.
///
/// - `individual`: the single-run views of each drawn case.
/// - `comparison`: the cross-run views `PerformanceComparison-Evaluations`,
///   `PerformanceComparison-Cost`, and `PerformanceComparisonFinal`.
/// - `sensitivity`: the one-option views `OptionSensitivity/<option>/<reference ID>/Sensitivity`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchPlotFamily {
    /// The single-run views of each drawn case.
    Individual,
    /// The cross-run comparison views.
    Comparison,
    /// The one-option sensitivity views.
    Sensitivity,
}

impl BatchPlotFamily {
    /// Every family, in drawing order.
    pub const ALL: [Self; 3] = [Self::Individual, Self::Comparison, Self::Sensitivity];

    /// Return the interface name: `individual`, `comparison`, or `sensitivity`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Individual => "individual",
            Self::Comparison => "comparison",
            Self::Sensitivity => "sensitivity",
        }
    }

    /// Return the family that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|family| designopt_core::choice_names::choice_name_matches(name, family.as_str()))
    }
}
designopt_core::assert_choice_names!(BatchPlotFamily);

/// Availability of the comparison series of one batch run.
///
/// - `available`: at least one retained iteration has finite values of all three metrics: the
///   measure, the sample purity, and the cumulative evaluations.
/// - `processed-unavailable`: the run retained iterations, but no iteration has finite values of
///   all three metrics.
/// - `unavailable`: the run retained no history (`history` is `None` or empty).
///
/// The status describes the evidence, not the quality of the run. A run without retained history is
/// unavailable, not a run with zero measure. The batch figures leave out only `unavailable` runs,
/// because they have nothing to draw; a `processed-unavailable` run keeps its row and name, and its
/// nonfinite values draw nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchSeriesStatus {
    /// Some iteration has finite values of all three metrics.
    Available,
    /// Iterations exist, but none has finite values of all three metrics.
    ProcessedUnavailable,
    /// No retained iteration.
    Unavailable,
}

impl BatchSeriesStatus {
    /// Return the interface name: `available`, `processed-unavailable`, or `unavailable`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::ProcessedUnavailable => "processed-unavailable",
            Self::Unavailable => "unavailable",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 3] = [
        Self::Available,
        Self::ProcessedUnavailable,
        Self::Unavailable,
    ];

    /// Return the status that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|status| designopt_core::choice_names::choice_name_matches(name, status.as_str()))
    }
}
designopt_core::assert_choice_names!(BatchSeriesStatus);

/// Finite-value masks of the three comparison series of one batch run.
///
/// An entry is `true` where the series value is finite. `false` marks a missing or undefined
/// value: NaN, or plus or minus infinity. A mask keeps missing evidence apart from a numeric zero:
/// a zero measure is a measured value. Each mask has one entry per retained iteration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MetricAvailability {
    /// Mask of [`BatchMetricSeries::measure`].
    pub measure: Vec<bool>,
    /// Mask of [`BatchMetricSeries::purity`].
    pub purity: Vec<bool>,
    /// Mask of [`BatchMetricSeries::evaluations`].
    pub evaluations: Vec<bool>,
}

/// Comparison series of one batch run: measure, sample purity, and cumulative evaluations.
///
/// Each vector has one entry per retained iteration, in iteration order. A nonfinite value keeps
/// its position, so the three vectors stay aligned.
#[derive(Debug, Clone, Serialize)]
pub struct BatchMetricSeries {
    /// Case ID, or `box` for the box run of a component batch.
    pub id: String,
    /// Measure of the sampled candidate region before trimming, in the units of the configured
    /// measure. With a normalization, each value is divided by it and is dimensionless (1 means
    /// "as large as the box"). An unavailable component measure is NaN.
    pub measure: Vec<f64>,
    /// Sample purity of each iteration: the acceptable fraction of the samples before trimming,
    /// an estimate in `[0, 1]`.
    pub purity: Vec<f64>,
    /// Cumulative evaluation count of each iteration, as `f64`.
    pub evaluations: Vec<f64>,
    /// Finite-value masks of the three series.
    pub availability: MetricAvailability,
    /// Availability status (see [`BatchSeriesStatus`]).
    pub status: BatchSeriesStatus,
    /// Primary termination reason of the run. It serializes as its hyphenated name, such as
    /// `iteration-limit`.
    pub run_status: BatchRunStatus,
}

/// Primary termination reason of the run of one [`BatchMetricSeries`].
///
/// It serializes as the hyphenated name of the wrapped reason, such as `iteration-limit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum BatchRunStatus {
    /// Termination reason of a box run.
    Box(SsoTerminationReason),
    /// Termination reason of a component run.
    Component(ComponentTerminationReason),
}

/// Comparison series of the selected runs of a batch, with the measure normalization.
#[derive(Debug, Clone, Serialize)]
pub struct BatchMetricSeriesResult {
    /// One series per selected case, in case order.
    pub series: Vec<BatchMetricSeries>,
    /// Series of the box run of a component batch, with the ID `box` and the same normalization;
    /// `None` without a box run.
    pub box_series: Option<BatchMetricSeries>,
    /// Positive finite divisor of every measure, or `None` when the measures stay raw.
    pub normalization: Option<f64>,
}

/// The box geometry whose measure divides the measures of a component batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoxMeasureStage {
    /// The last measure before trimming of the box run: the sampled geometry. Default.
    #[default]
    LastSampledBeforeTrim,
    /// The measure of the returned box after final leanness (`BoxRunMetrics::final_measure`).
    FinalReturned,
}

impl BoxMeasureStage {
    /// Return the interface name: `last_sampled_before_trim` or `final_returned`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LastSampledBeforeTrim => "last_sampled_before_trim",
            Self::FinalReturned => "final_returned",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::LastSampledBeforeTrim, Self::FinalReturned];

    /// Return the stage that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another
    /// name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|stage| designopt_core::choice_names::choice_name_matches(name, stage.as_str()))
    }
}
designopt_core::assert_choice_names!(BoxMeasureStage);

/// How the measures of a component batch are normalized by a box measure.
///
/// `comparison` takes precedence over the box run. Without both, the measures stay raw.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BoxMeasureNormalization {
    /// The box geometry whose measure divides, when no `comparison` is given. Default
    /// [`BoxMeasureStage::LastSampledBeforeTrim`].
    pub stage: BoxMeasureStage,
    /// Explicit box measure in the units of the configured measure, finite and positive; `None`
    /// reads the box run. Default `None`.
    pub comparison: Option<f64>,
}

/// Return an input error with a message.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Require case IDs that are exactly unique.
///
/// An empty slice is valid. A `reference_id` that names no case is accepted.
/// Errors: `InvalidInput` when two IDs are equal.
fn check_case_ids<O>(cases: &[BatchCase<O>]) -> Result<()> {
    let mut seen = BTreeSet::new();
    if cases.iter().all(|case| seen.insert(case.id.as_str())) {
        Ok(())
    } else {
        Err(invalid("cases must have unique IDs"))
    }
}

/// Return the positions of the cases that `case_ids` selects, in case order.
///
/// `case_ids` holds exact IDs in any order, and a repeated ID selects its case once; `None` selects
/// every case. Errors: `InvalidInput` for an empty selection and for unknown IDs, which the message
/// lists once each, in request order.
fn selected_positions<O>(
    cases: &[BatchCase<O>],
    case_ids: Option<&[String]>,
) -> Result<Vec<usize>> {
    let Some(requested) = case_ids else {
        return Ok((0..cases.len()).collect());
    };
    if requested.is_empty() {
        return Err(invalid(
            "case_ids must name at least one case; pass None to select every case",
        ));
    }
    let known: BTreeSet<&str> = cases.iter().map(|case| case.id.as_str()).collect();
    let mut unknown: Vec<&str> = Vec::new();
    for id in requested {
        if !known.contains(id.as_str()) && !unknown.contains(&id.as_str()) {
            unknown.push(id);
        }
    }
    if !unknown.is_empty() {
        return Err(invalid(format!("unknown case_ids: {}", unknown.join(", "))));
    }
    let chosen: BTreeSet<&str> = requested.iter().map(String::as_str).collect();
    Ok(cases
        .iter()
        .enumerate()
        .filter(|(_, case)| chosen.contains(case.id.as_str()))
        .map(|(index, _)| index)
        .collect())
}

/// Return the series of one run from its aligned values.
///
/// An unavailable measure is NaN. `normalization` `None` keeps the measures raw.
fn series(
    id: &str,
    measure: Vec<f64>,
    purity: Vec<f64>,
    evaluations: Vec<f64>,
    normalization: Option<f64>,
    run_status: BatchRunStatus,
) -> BatchMetricSeries {
    let measure: Vec<f64> = match normalization {
        Some(divisor) => measure.into_iter().map(|value| value / divisor).collect(),
        None => measure,
    };
    let mask = |values: &[f64]| values.iter().map(|v| v.is_finite()).collect::<Vec<bool>>();
    let availability = MetricAvailability {
        measure: mask(&measure),
        purity: mask(&purity),
        evaluations: mask(&evaluations),
    };
    let status = if measure.is_empty() {
        BatchSeriesStatus::Unavailable
    } else if (0..measure.len())
        .any(|i| availability.measure[i] && availability.purity[i] && availability.evaluations[i])
    {
        BatchSeriesStatus::Available
    } else {
        BatchSeriesStatus::ProcessedUnavailable
    };
    BatchMetricSeries {
        id: id.to_string(),
        measure,
        purity,
        evaluations,
        availability,
        status,
        run_status,
    }
}

/// Return the series of one box run. A `history` of `None` or an empty history is unavailable.
fn box_series(id: &str, metrics: &BoxRunMetrics, normalization: Option<f64>) -> BatchMetricSeries {
    let history = metrics.history.as_deref().unwrap_or_default();
    series(
        id,
        history.iter().map(|m| m.measure_before_trim).collect(),
        history.iter().map(|m| m.purity_before_trim).collect(),
        history
            .iter()
            .map(|m| m.cumulative_evaluations as f64)
            .collect(),
        normalization,
        BatchRunStatus::Box(metrics.termination_reason),
    )
}

/// Return the series of one component run; an unavailable measure (`None`) becomes NaN.
fn component_series(
    id: &str,
    metrics: &ComponentRunMetrics,
    normalization: Option<f64>,
) -> BatchMetricSeries {
    let history = metrics.history.as_deref().unwrap_or_default();
    series(
        id,
        history
            .iter()
            .map(|m| m.measure_before_trim.unwrap_or(f64::NAN))
            .collect(),
        history.iter().map(|m| m.purity_before_trim).collect(),
        history
            .iter()
            .map(|m| m.cumulative_evaluations as f64)
            .collect(),
        normalization,
        BatchRunStatus::Component(metrics.termination_reason),
    )
}

/// Return the comparison series of a box batch without drawing a figure.
///
/// `cases` need exactly unique IDs; the option type `O` is free, so declared and typed cases both
/// work. `metrics` holds one run per case, in case order. `case_ids` holds the exact IDs of the cases
/// to return; `None` returns every case. The result keeps the case order, whatever the request order,
/// and an empty batch gives an empty result. The measures stay raw, so `box_series` and
/// `normalization` are `None`. A `history` of `None` or an empty history gives `unavailable` and empty
/// vectors, never zeros. A nonfinite value is `false` in its mask; it does not fail. The function
/// draws nothing, runs no model, and draws no random number.
///
/// # Errors
///
/// `InvalidInput`, checked in this order:
/// - `cases` and `metrics` of different length, checked on the full batch, so selecting fewer cases
///   does not repair a misaligned batch;
/// - two equal case IDs;
/// - an empty `case_ids` selection;
/// - unknown `case_ids`.
///
/// A `reference_id` that names no case is accepted, because the series do not use it.
pub fn batch_box_metric_series<O>(
    cases: &[BatchCase<O>],
    metrics: &[&BoxRunMetrics],
    case_ids: Option<&[String]>,
) -> Result<BatchMetricSeriesResult> {
    if cases.len() != metrics.len() {
        return Err(invalid("cases and metrics must have equal length"));
    }
    check_case_ids(cases)?;
    let selected = selected_positions(cases, case_ids)?;
    Ok(BatchMetricSeriesResult {
        series: selected
            .into_iter()
            .map(|index| box_series(&cases[index].id, metrics[index], None))
            .collect(),
        box_series: None,
        normalization: None,
    })
}

/// Return the divisor of the measures of a component batch.
///
/// The divisor is `comparison` when given; else the last measure before trimming of the box run
/// (`LastSampledBeforeTrim`) or its `final_measure` (`FinalReturned`); `None` without a box run and
/// without `comparison`. Errors: the normalization errors of [`batch_component_metric_series`].
fn box_measure_divisor(
    box_run: Option<&BoxRunMetrics>,
    normalization: &BoxMeasureNormalization,
) -> Result<Option<f64>> {
    let divisor = if let Some(value) = normalization.comparison {
        value
    } else if let Some(metrics) = box_run {
        match normalization.stage {
            BoxMeasureStage::LastSampledBeforeTrim => metrics
                .history
                .as_deref()
                .and_then(<[_]>::last)
                .map(|last| last.measure_before_trim)
                .ok_or_else(|| {
                    invalid(
                        "box_result has no retained measure history; supply box_measure_comparison",
                    )
                })?,
            BoxMeasureStage::FinalReturned => {
                if !metrics.final_measure.is_finite() {
                    return Err(invalid(
                        "final returned box measure is unavailable; supply box_measure_comparison",
                    ));
                }
                metrics.final_measure
            }
        }
    } else {
        return match normalization.stage {
            BoxMeasureStage::FinalReturned => Err(invalid(
                "final returned box measure is unavailable; supply box_result",
            )),
            BoxMeasureStage::LastSampledBeforeTrim => Ok(None),
        };
    };
    if !(divisor.is_finite() && divisor > 0.0) {
        return Err(invalid(
            "box_measure_comparison must be finite and positive",
        ));
    }
    Ok(Some(divisor))
}

/// Return the comparison series of a component batch without drawing a figure.
///
/// `cases`, `metrics`, and `case_ids` are as in [`batch_box_metric_series`], with component runs.
/// `box_run` is the box run of the same problem; its series is `box_series`, with the ID `box`.
/// `normalization` selects the divisor ([`BoxMeasureNormalization`]). Each measure is divided by the
/// divisor: a component measure of 20 becomes 1 against a sampled box measure of 20, or 4 against a
/// returned box measure of 5. A normalized measure is dimensionless. The sample purity belongs to the
/// sampled geometry, so it is never divided. `normalization` in the result is the divisor, or `None`
/// when the measures stay raw (no box run and no `comparison`). An unavailable component measure is
/// NaN with a `false` mask. A box run without history is accepted with `comparison`, or with
/// `FinalReturned` and a finite `final_measure`; its series is then `unavailable`.
///
/// # Errors
///
/// `InvalidInput`, checked in this order:
/// - `cases` and `metrics` of different length, and two equal case IDs;
/// - `FinalReturned` without a box run and without `comparison`;
/// - `LastSampledBeforeTrim` with a box run without history and without `comparison`;
/// - `FinalReturned` with a nonfinite `final_measure` and without `comparison`;
/// - a divisor that is not finite and positive;
/// - the case-selection errors of [`batch_box_metric_series`].
pub fn batch_component_metric_series<O>(
    cases: &[BatchCase<O>],
    metrics: &[&ComponentRunMetrics],
    box_run: Option<&BoxRunMetrics>,
    normalization: &BoxMeasureNormalization,
    case_ids: Option<&[String]>,
) -> Result<BatchMetricSeriesResult> {
    if cases.len() != metrics.len() {
        return Err(invalid("cases and metrics must have equal length"));
    }
    check_case_ids(cases)?;
    let divisor = box_measure_divisor(box_run, normalization)?;
    let selected = selected_positions(cases, case_ids)?;
    Ok(BatchMetricSeriesResult {
        series: selected
            .into_iter()
            .map(|index| component_series(&cases[index].id, metrics[index], divisor))
            .collect(),
        box_series: box_run.map(|metrics| box_series("box", metrics, divisor)),
        normalization: divisor,
    })
}

/// Source of the option values of a sensitivity selection.
///
/// - `executed`: the options that each run used, after the batch case limits
///   (`BatchBoxRun::executed_options`, `BatchComponentRun::executed_options`).
/// - `declared`: the option values of the batch cases. They can differ from the options that
///   ran, for example when case limits cap a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OptionValueSource {
    /// Values from the executed options records.
    Executed,
    /// Values from the declared batch-case options.
    Declared,
}

impl OptionValueSource {
    /// Return the interface name: `executed` or `declared`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Executed => "executed",
            Self::Declared => "declared",
        }
    }

    /// Every choice, in declaration order.
    pub const ALL: [Self; 2] = [Self::Executed, Self::Declared];

    /// Return the source that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None` for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|source| designopt_core::choice_names::choice_name_matches(name, source.as_str()))
    }
}
designopt_core::assert_choice_names!(OptionValueSource);

/// Where a sensitivity selection reads option values.
#[derive(Debug, Clone, Copy)]
pub enum OptionValues<'a> {
    /// The declared case options only.
    Declared,
    /// The executed options of box runs, one record per case, in case order.
    ExecutedBox(&'a [BoxSsoOptions]),
    /// The executed options of component runs, one record per case, in case order.
    ExecutedComponent(&'a [ComponentSsoOptions]),
}

/// Runs that show the effect of one numeric option against one reference case.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SensitivitySelection {
    /// Zero-based position of the reference case in the given cases.
    pub reference_index: usize,
    /// ID of the reference case.
    pub reference_id: String,
    /// Option whose effect the selection shows.
    pub option_name: String,
    /// Source of the option values.
    pub value_source: OptionValueSource,
    /// Positions of the reference and of every case that names it as reference and has a finite
    /// real value of the option, sorted by that value (stable for ties: the reference first, then
    /// case order). These runs can also change other options.
    pub related_indices: Vec<usize>,
    /// Option values of the related cases, in the same order; finite.
    pub related_values: Vec<f64>,
    /// Positions of the reference and of the related cases that differ from it in this option
    /// alone, sorted by value (stable); at least two.
    pub individual_indices: Vec<usize>,
    /// Option values of the individual cases, in the same order.
    pub individual_values: Vec<f64>,
}

/// The value of one option name in one case.
#[derive(Debug, Clone)]
enum OptionCell<'a> {
    /// The case does not declare the name.
    Absent,
    /// The declared value.
    Declared(&'a BatchOptionValue),
    /// The executed value of a held name, as the JSON value of the options record.
    Executed(Value),
}

impl OptionCell<'_> {
    /// Return whether the case has the name (an executed name is present in every case).
    fn present(&self) -> bool {
        !matches!(self, Self::Absent)
    }

    /// Return the value as a finite real number that is not a Boolean, or `None`.
    fn number(&self) -> Option<f64> {
        let value = match self {
            Self::Declared(BatchOptionValue::Number(value)) => *value,
            Self::Executed(Value::Number(value)) => value.as_f64()?,
            _ => return None,
        };
        value.is_finite().then_some(value)
    }

    /// Return whether two values are the same: equal variants and content, NaN equal to NaN.
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Absent, Self::Absent) => true,
            (Self::Declared(a), Self::Declared(b)) => same_declared(a, b),
            (Self::Executed(a), Self::Executed(b)) => a == b,
            _ => false,
        }
    }
}

/// Return whether two declared values are the same: equal variants and equal content, with NaN
/// equal to NaN inside `Number`, `Matrix`, and nested `Cells` (the derived `PartialEq` treats NaN
/// as unequal). A Boolean never equals a number.
fn same_declared(a: &BatchOptionValue, b: &BatchOptionValue) -> bool {
    let number = |x: f64, y: f64| x == y || (x.is_nan() && y.is_nan());
    match (a, b) {
        (BatchOptionValue::Blank, BatchOptionValue::Blank) => true,
        (BatchOptionValue::Boolean(x), BatchOptionValue::Boolean(y)) => x == y,
        (BatchOptionValue::Number(x), BatchOptionValue::Number(y)) => number(*x, *y),
        (BatchOptionValue::Text(x), BatchOptionValue::Text(y)) => x == y,
        (BatchOptionValue::Matrix(x), BatchOptionValue::Matrix(y)) => {
            x.dim() == y.dim() && x.iter().zip(y).all(|(p, q)| number(*p, *q))
        }
        (BatchOptionValue::Cells(x), BatchOptionValue::Cells(y)) => {
            x.len() == y.len()
                && x.iter().zip(y).all(|(r, s)| {
                    r.len() == s.len() && r.iter().zip(s).all(|(p, q)| same_declared(p, q))
                })
        }
        _ => false,
    }
}

/// Return a count schedule as JSON: one entry gives the number, more entries an array.
fn schedule_value(counts: &[usize]) -> Value {
    match counts {
        [count] => Value::from(*count),
        _ => Value::from(counts.to_vec()),
    }
}

/// Return a resolved component schedule as JSON: `Fixed(n)` gives `n`, `Values` the entry rule of
/// [`schedule_value`].
fn component_schedule_value(schedule: &ComponentCountSchedule) -> Value {
    match schedule {
        ComponentCountSchedule::Fixed(count) => Value::from(*count),
        ComponentCountSchedule::Values(counts) => schedule_value(counts),
    }
}

/// Return a component count schedule as a plain value: the JSON of `ComponentCountSchedule::Fixed(n)`
/// (`{"fixed": n}`) gives the number `n`, and the JSON of `Values(v)` (`{"values": v}`) gives the array
/// `v`. Any other value is returned unchanged. The padding schedules of component options are such fields.
fn plain_schedule(value: Value) -> Value {
    if let Value::Object(entries) = &value
        && entries.len() == 1
        && let Some(inner) = entries.get("fixed").or_else(|| entries.get("values"))
    {
        return inner.clone();
    }
    value
}

/// Return the value at a dotted path of a JSON record, or `Null` when the path is missing.
fn json_at(record: &Value, path: &str) -> Value {
    path.split('.')
        .try_fold(record, |value, part| value.get(part))
        .cloned()
        .unwrap_or(Value::Null)
}

/// Return whether the executed options of a workflow hold a declared column name.
///
/// A `Field`, `NumberSamples`, `GrowthAdaptation`, or `SaveGroup` column is held. An `Unsupported`,
/// `Shape`, `CandidateSamplerOptions`, or `GrowthAdaptationOptions` column, or a name without a
/// column, is not held: the declared presence and value apply. The `match` lists every kind, so a
/// new kind cannot be classified silently.
fn held(workflow: &TableWorkflow, name: &str) -> bool {
    match workflow.column(name) {
        Some(
            TableColumn::Field(_)
            | TableColumn::NumberSamples
            | TableColumn::GrowthAdaptation
            | TableColumn::SaveGroup(_),
        ) => true,
        Some(
            TableColumn::Unsupported
            | TableColumn::Shape
            | TableColumn::CandidateSamplerOptions
            | TableColumn::GrowthAdaptationOptions,
        )
        | None => false,
    }
}

/// Return the executed value of a held column name.
///
/// The rules are stated on [`sensitivity_selections`]. A one-entry schedule is a number.
fn executed_value(
    kind: TableColumn,
    name: &str,
    record: &Value,
    phases: (usize, usize),
    schedules: &(Value, Value),
) -> Value {
    match (name, kind) {
        ("maximum_iterations", _) => Value::from(phases.0 + phases.1),
        ("maximum_exploration_iterations", _) => Value::from(phases.0),
        ("maximum_consolidation_iterations", _) => Value::from(phases.1),
        ("exploration_samples", _) => schedules.0.clone(),
        ("consolidation_samples", _) => schedules.1.clone(),
        (_, TableColumn::NumberSamples) => {
            if schedules.0 == schedules.1 {
                schedules.0.clone()
            } else {
                json_at(record, "number_samples")
            }
        }
        (_, TableColumn::Field(path)) => plain_schedule(json_at(record, path)),
        (_, TableColumn::SaveGroup(field)) => json_at(record, field),
        (_, TableColumn::GrowthAdaptation) => json_at(record, "growth_adaptation"),
        (
            _,
            TableColumn::Unsupported
            | TableColumn::Shape
            | TableColumn::CandidateSamplerOptions
            | TableColumn::GrowthAdaptationOptions,
        ) => Value::Null,
    }
}

/// The executed facts of one options record that the executed values read.
struct ExecutedRecord {
    /// JSON value of the options record.
    record: Value,
    /// Phase iteration limits of `phase_iterations()`.
    phases: (usize, usize),
    /// Resolved exploration and consolidation schedules as JSON.
    schedules: (Value, Value),
}

/// Return the JSON value of an executed options record.
///
/// Errors: `InvalidInput` when the record does not serialize, which the derived serializers of the
/// options records never do.
fn encode(options: &impl Serialize) -> Result<Value> {
    serde_json::to_value(options)
        .map_err(|error| invalid(format!("executed options cannot be read: {error}")))
}

/// Return the JSON record, the phase limits, and the resolved schedules of every executed record,
/// or `None` for declared values.
///
/// Errors: the validation error of `phase_iterations()` for an invalid record, and the error of
/// [`encode`].
fn executed_records(values: OptionValues<'_>) -> Result<Option<Vec<ExecutedRecord>>> {
    match values {
        OptionValues::Declared => Ok(None),
        OptionValues::ExecutedBox(records) => records
            .iter()
            .map(|options| {
                let phase = |counts: &[usize]| {
                    if counts.is_empty() {
                        schedule_value(&[options.number_samples])
                    } else {
                        schedule_value(counts)
                    }
                };
                Ok(ExecutedRecord {
                    record: encode(options)?,
                    phases: options.phase_iterations()?,
                    schedules: (
                        phase(&options.exploration_samples),
                        phase(&options.consolidation_samples),
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
        OptionValues::ExecutedComponent(records) => records
            .iter()
            .map(|options| {
                Ok(ExecutedRecord {
                    record: encode(options)?,
                    phases: options.phase_iterations()?,
                    schedules: (
                        component_schedule_value(&resolved_schedule(
                            options,
                            OptimizationPhase::Exploration,
                        )),
                        component_schedule_value(&resolved_schedule(
                            options,
                            OptimizationPhase::Consolidation,
                        )),
                    ),
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
    }
}

/// Select the runs that show the effect of each numeric option, one reference case at a time.
///
/// A one-option-at-a-time selection shows the effect of one option only when the other options of
/// the compared runs agree: the related runs alone mix the effects of every option that they change.
/// `cases` are declared batch cases with exactly unique IDs. `reference_id` links a case to its
/// reference; a case can be its own reference, and a `reference_id` that names no case forms no group.
/// `values` selects the source of the option values ([`OptionValues`]).
///
/// The output lists the groups in first-appearance order of their reference IDs, then the option
/// names in the order of their first appearance in the case options. The names of one case come in
/// sorted order, because [`BatchConfiguration`] is a `BTreeMap`. Indices are zero-based positions in
/// `cases`, and values are finite. An empty batch gives an empty output.
///
/// Rules:
///
/// 1. The option names are the union of the declared option names of all cases.
/// 2. A group is a distinct `Some(reference_id)` that equals the ID of a case exactly, as the
///    batch runner compares IDs.
/// 3. The reference value must be a finite real number that is not a Boolean.
/// 4. The related runs are the reference and the cases of the group with a finite real value.
/// 5. The individual runs are the reference and the related runs whose value differs from the
///    reference value while every other option name matches the reference. A missing name
///    differs from a present one. Values compare exactly by variant and content, with NaN equal
///    to NaN, so `Boolean(true)` and `Number(1.0)` differ.
/// 6. Each group is sorted by option value; ties keep the reference first, then the case order.
/// 7. A selection exists only when the individual group has two or more runs. Two individual runs
///    always have two distinct values.
///
/// Executed values attribute an effect only to settings that ran. With `ExecutedBox` or
/// `ExecutedComponent`, a declared name that the executed options hold (a plain option column,
/// `number_samples`, `growth_adaptation`, or a `save_*` column of a grouped retention field) is
/// present in every case with its executed value, and the selection has `value_source = executed`.
/// Any other name keeps its declared presence and value, and `value_source = declared`. Such names are
/// the shape columns, `candidate_sampler_options`, `growth_adaptation_options`,
/// `save_sampling_box_before_trim`, `save_sampling_box_after_trim`, and names without a column, such as
/// a component `measure_options`. Their values are not numeric, so they never form a selection. They
/// can still change the individual group: a case that declares a default value, such as
/// `use_shape_samples_exploration = true`, differs from a reference that does not declare the name.
/// The executed values state what ran:
///
/// - `maximum_iterations`: the sum of the two phase iteration counts;
/// - `maximum_exploration_iterations` and `maximum_consolidation_iterations`: those counts;
/// - `exploration_samples` and `consolidation_samples`: the resolved phase schedule (box: the
///   phase vector, or `[number_samples]` when it is empty; component: the phase schedule, the
///   sample schedule, or `number_samples`);
/// - `number_samples`: the common resolved schedule when the two are equal, else the
///   `number_samples` field, which holds only the first entry of a box schedule vector;
/// - a `save_*` column of a grouped retention field: the grouped field, so cases that declare
///   different flags of one group can match;
/// - any other held name: the JSON value of the record at the column path, so `growth_rate` is
///   the requested rate before clipping; a component count schedule (such as `minimum_padding`)
///   reads as its count or its entry array.
///
/// A one-entry schedule reads as its number, also before the `number_samples` comparison.
/// Executed values compare as JSON values. Example: cases with a declared `maximum_iterations` of
/// 40 and 20 under a batch iteration cap of 3 both run 3 + 3 iterations; their executed totals are
/// both 6, so no selection shows an effect that the cap removed.
///
/// # Errors
///
/// `InvalidInput` for two equal case IDs, for an executed slice whose length differs from the number
/// of cases, and for an executed record whose phase iteration counts do not resolve. A `reference_id`
/// that names no case is accepted.
pub fn sensitivity_selections(
    cases: &[BatchCase<BatchConfiguration>],
    values: OptionValues<'_>,
) -> Result<Vec<SensitivitySelection>> {
    check_case_ids(cases)?;
    let executed_count = match values {
        OptionValues::Declared => None,
        OptionValues::ExecutedBox(records) => Some(records.len()),
        OptionValues::ExecutedComponent(records) => Some(records.len()),
    };
    if executed_count.is_some_and(|count| count != cases.len()) {
        return Err(invalid("executed_options must have one entry per case"));
    }
    if cases.is_empty() {
        return Ok(Vec::new());
    }
    let workflow = match values {
        OptionValues::ExecutedComponent(_) => &COMPONENT_TABLE,
        OptionValues::Declared | OptionValues::ExecutedBox(_) => &BOX_TABLE,
    };
    let executed = executed_records(values)?;
    let mut names: Vec<&str> = Vec::new();
    for case in cases {
        for name in case.options.keys() {
            if !names.contains(&name.as_str()) {
                names.push(name);
            }
        }
    }
    let held_names: Vec<bool> = names
        .iter()
        .map(|name| executed.is_some() && held(workflow, name))
        .collect();
    // One row per case: the cell of every name.
    let table: Vec<Vec<OptionCell<'_>>> = cases
        .iter()
        .enumerate()
        .map(|(index, case)| {
            names
                .iter()
                .zip(&held_names)
                .map(|(name, &is_held)| match (&executed, is_held) {
                    (Some(records), true) => {
                        let record = &records[index];
                        let kind = workflow
                            .column(name)
                            .expect("a held name has a table column");
                        OptionCell::Executed(executed_value(
                            kind,
                            name,
                            &record.record,
                            record.phases,
                            &record.schedules,
                        ))
                    }
                    _ => case
                        .options
                        .get(*name)
                        .map_or(OptionCell::Absent, OptionCell::Declared),
                })
                .collect()
        })
        .collect();
    let mut groups: Vec<&str> = Vec::new();
    for case in cases {
        if let Some(reference) = case.reference_id.as_deref()
            && !groups.contains(&reference)
        {
            groups.push(reference);
        }
    }
    let mut selections = Vec::new();
    for reference_id in groups {
        let Some(reference_index) = cases.iter().position(|case| case.id == reference_id) else {
            continue;
        };
        let reference = &table[reference_index];
        let derived: Vec<usize> = (0..cases.len())
            .filter(|&index| {
                index != reference_index
                    && cases[index].reference_id.as_deref() == Some(reference_id)
            })
            .collect();
        // The names in which each derived case differs from the reference, by presence or by
        // value. A case varies one option alone when no other name is here.
        let differences: Vec<Vec<usize>> = derived
            .iter()
            .map(|&index| {
                (0..names.len())
                    .filter(|&name| {
                        table[index][name].present() != reference[name].present()
                            || !table[index][name].same(&reference[name])
                    })
                    .collect()
            })
            .collect();
        for (name, option_name) in names.iter().enumerate() {
            let Some(_) = reference[name].number() else {
                continue;
            };
            // The finite real values of the related runs: the reference first, then the derived
            // cases in case order. A stable sort keeps that order for ties.
            let mut related: Vec<(usize, f64)> = std::iter::once(reference_index)
                .chain(derived.iter().copied())
                .filter_map(|index| table[index][name].number().map(|value| (index, value)))
                .collect();
            let mut individual: Vec<(usize, f64)> = related
                .iter()
                .copied()
                .filter(|&(index, _)| {
                    index == reference_index || {
                        let position = derived
                            .iter()
                            .position(|&d| d == index)
                            .expect("a related case is the reference or derived");
                        !table[index][name].same(&reference[name])
                            && differences[position].iter().all(|&other| other == name)
                    }
                })
                .collect();
            if individual.len() < 2 {
                // No run changes this option alone, so no view can show its effect.
                continue;
            }
            // The values are finite, so the comparison is total; `sort_by` is stable.
            let by_value = |a: &(usize, f64), b: &(usize, f64)| {
                a.1.partial_cmp(&b.1).expect("finite option values compare")
            };
            related.sort_by(by_value);
            individual.sort_by(by_value);
            selections.push(SensitivitySelection {
                reference_index,
                reference_id: cases[reference_index].id.clone(),
                option_name: (*option_name).to_string(),
                value_source: if held_names[name] {
                    OptionValueSource::Executed
                } else {
                    OptionValueSource::Declared
                },
                related_indices: related.iter().map(|(index, _)| *index).collect(),
                related_values: related.iter().map(|(_, value)| *value).collect(),
                individual_indices: individual.iter().map(|(index, _)| *index).collect(),
                individual_values: individual.iter().map(|(_, value)| *value).collect(),
            });
        }
    }
    Ok(selections)
}
