//! Shared reference comparisons and results-file records of the tutorial lessons.
//!
//! Behavior: the lessons print one reference comparison table with [`say_reference_comparisons`] and build
//! the values of `Results.json` ([`crate::run_results`]) with the record builders of this module. A
//! comparison row ([`ReferenceComparison`]) holds the volume of a computed region, the volume of its
//! analytic reference, their ratio, and the sampled purity of new validation designs. The builders return
//! `serde_json::Value` objects whose counts are JSON integers and whose floats come from the
//! [`crate::run_results`] helpers, so a missing or nonfinite measure is the unavailable tag and never zero.
//! DesignOptPy has the same builders with the same names and keys (`examples/tutorials/_lesson_records.py`).
//!
//! Theory: a reference comparison sets a computed region beside the largest good region of the same shape,
//! when the problem has such an analytic reference. Without physical feasibility requirements, the
//! acceptable designs are the good designs. Then a ratio above one of an exact volume, such as a box volume,
//! proves that the region holds bad designs, so a larger region is not a better region. A Monte Carlo volume
//! estimate, such as the measure of a planar component region (`MeasureEstimate::exact` false), has sampling
//! error. Its ratio can exceed one although the region holds only good designs, so such a ratio alone
//! proves nothing. Sampled purity is the fraction of acceptable designs among new uniform validation designs
//! in the region. It is a Monte Carlo estimate with the standard error `sqrt(p * (1 - p) / n)`, at most
//! 0.005 for 10000 designs. A purity of one does not prove that every design in the region is acceptable.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_sso::batch::{DescriptiveStatistics, postprocess_box, postprocess_components};
use designopt_sso::components::{ComponentOptimizationResult, ComponentTerminationReason};
use designopt_sso::{BoxOptimizationResult, OptimizationPhase, SsoTerminationReason};
use serde_json::{Map, Value};

use crate::RunOutput;
use crate::run_results::{number, numbers, optional_number};

/// One row of a reference comparison table.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceComparison {
    /// Region label, for example `"Sphere box (3 variables)"`.
    pub name: String,
    /// Nonnegative measure of the region: a volume, or an area in two variables. `None` when unavailable.
    pub volume: Option<f64>,
    /// Positive measure of the largest good region of the same shape, or `None` when the problem has no
    /// analytic reference.
    pub reference_volume: Option<f64>,
    /// `volume / reference_volume`, or `None` when either is unavailable.
    pub volume_ratio: Option<f64>,
    /// Fraction of acceptable validation designs in `[0, 1]`, or `None` when no validation design was evaluated.
    pub purity: Option<f64>,
    /// Requested number of validation designs.
    pub validation_sample_count: usize,
    /// Fraction of useful validation designs in `[0, 1]` when the lesson labels usefulness, otherwise `None`.
    pub useful_fraction: Option<f64>,
}

/// Return one comparison row from a region measure, a reference, and validation labels.
///
/// Inputs: `name`, the region label; `volume`, a finite, nonnegative region measure or `None` when
/// unavailable; `reference_volume`, a finite, positive analytic reference measure or `None` without a
/// reference; `labels`, the acceptance label of each evaluated validation design, at most
/// `validation_sample_count` labels (an empty slice gives the purity `None`); `validation_sample_count`, the
/// requested number of validation designs; `useful`, the usefulness label of each evaluated validation design,
/// aligned with `labels`, or `None` when the lesson does not label usefulness.
///
/// Output: the row. `volume_ratio` is `volume / reference_volume` when both are available, `purity` the
/// fraction of `true` labels, and `useful_fraction` the fraction of `true` usefulness labels when `useful` is
/// given and nonempty. A missing value stays `None`: a ratio or a purity is never invented for missing
/// evidence, and zero never stands for unavailable.
///
/// Errors (`InvalidInput`): `volume must be finite and nonnegative; received {volume}`,
/// `reference_volume must be finite and positive; received {value}`,
/// `labels hold {n} designs, more than validation_sample_count {count}`, and
/// `useful must hold one label per validation design`.
pub fn reference_comparison(
    name: &str,
    volume: Option<f64>,
    reference_volume: Option<f64>,
    labels: &[bool],
    validation_sample_count: usize,
    useful: Option<&[bool]>,
) -> Result<ReferenceComparison> {
    if let Some(volume) = volume
        && (!volume.is_finite() || volume < 0.0)
    {
        return Err(invalid(format!(
            "volume must be finite and nonnegative; received {volume}"
        )));
    }
    if let Some(reference) = reference_volume
        && (!reference.is_finite() || reference <= 0.0)
    {
        return Err(invalid(format!(
            "reference_volume must be finite and positive; received {reference}"
        )));
    }
    if labels.len() > validation_sample_count {
        return Err(invalid(format!(
            "labels hold {} designs, more than validation_sample_count {validation_sample_count}",
            labels.len()
        )));
    }
    let useful_fraction = match useful {
        Some(useful) if useful.len() != labels.len() => {
            return Err(invalid(
                "useful must hold one label per validation design".into(),
            ));
        }
        Some(useful) => true_fraction(useful),
        None => None,
    };
    Ok(ReferenceComparison {
        name: name.to_owned(),
        volume,
        reference_volume,
        volume_ratio: volume.zip(reference_volume).map(|(v, r)| v / r),
        purity: true_fraction(labels),
        validation_sample_count,
        useful_fraction,
    })
}

/// Return the fraction of `true` entries, or `None` for an empty slice.
fn true_fraction(labels: &[bool]) -> Option<f64> {
    (!labels.is_empty())
        .then(|| labels.iter().filter(|label| **label).count() as f64 / labels.len() as f64)
}

/// Print the reference comparison table of the rows through the console record of a run.
///
/// Behavior: the function prints a blank line, the header
/// `Size and sampled purity of the result (N uniform validation samples per region)`, the column names
/// Region, Volume, Reference, Ratio, and Purity, one line per row, and a blank line. Volume and reference use
/// four significant digits (`format_general(value, 4)`, the `%.4g` text of DesignOptPy), the ratio three
/// decimals, and the purity four decimals. A row without a reference prints `none` for the reference and `-`
/// for the ratio; an unavailable volume or purity prints `-`. When at least one row has a reference, two lines
/// that explain the ratio follow the rows: a ratio above 1 proves bad designs only for an exact volume, because
/// a Monte Carlo volume estimate can exceed the reference by sampling error alone. The text equals the
/// DesignOptPy table for the same numbers.
///
/// Inputs: `out`, the run output; `rows`, nonempty rows that share one `validation_sample_count`, because the
/// header states one count. Output: nothing; every line goes to the console and to `Console Output.txt`.
///
/// Errors (`InvalidInput`): `rows must not be empty` and `rows must share one validation_sample_count`, before
/// any line is printed.
pub fn say_reference_comparisons(out: &RunOutput, rows: &[ReferenceComparison]) -> Result<()> {
    let Some(first) = rows.first() else {
        return Err(invalid("rows must not be empty".into()));
    };
    let count = first.validation_sample_count;
    if rows.iter().any(|row| row.validation_sample_count != count) {
        return Err(invalid(
            "rows must share one validation_sample_count".into(),
        ));
    }
    out.say("");
    out.say(format_args!(
        "Size and sampled purity of the result ({count} uniform validation samples per region)"
    ));
    // Columns: region name left-aligned in 28 characters, then right-aligned values.
    out.say(format_args!(
        "  {:<28} {:>10} {:>10} {:>8} {:>8}",
        "Region", "Volume", "Reference", "Ratio", "Purity"
    ));
    for row in rows {
        let volume = row
            .volume
            .map_or_else(|| "-".to_owned(), |value| format_general(value, 4));
        let reference = row
            .reference_volume
            .map_or_else(|| "none".to_owned(), |value| format_general(value, 4));
        let ratio = row
            .volume_ratio
            .map_or_else(|| "-".to_owned(), |value| format!("{value:.3}"));
        let purity = row
            .purity
            .map_or_else(|| "-".to_owned(), |value| format!("{value:.4}"));
        out.say(format_args!(
            "  {:<28} {volume:>10} {reference:>10} {ratio:>8} {purity:>8}",
            row.name
        ));
    }
    if rows.iter().any(|row| row.reference_volume.is_some()) {
        out.say(
            "  Ratio is the volume divided by the analytical reference volume. For an exact volume, a ratio above 1 means that the region contains bad designs, even when its sampled purity is close to 1.",
        );
        out.say(
            "  A Monte Carlo volume estimate has sampling error, so its ratio can exceed 1 although the region holds only good designs.",
        );
    }
    out.say("");
    Ok(())
}

/// Return the bounds of a box as a results-file record.
///
/// Input: a box. Output: `{"lower": [...], "upper": [...]}` with one float per variable; an infinite bound is
/// its nonfinite tag.
pub fn bounds_record(design_box: &DesignBox) -> Value {
    object([
        ("lower", numbers(design_box.lower().iter().copied())),
        ("upper", numbers(design_box.upper().iter().copied())),
    ])
}

/// Return the search record of a box search for the results file.
///
/// Input: a completed box search that retained its history (`BoxSsoOptions::retain_history`). The history
/// comes from `designopt_sso::batch::postprocess_box`.
///
/// Output: an object with `termination_reason` and `termination_reasons` (the hyphenated text values, such as
/// `consolidation-complete`), `iterations` (`n_iterations`), `evaluated_rows` (both JSON integers),
/// `final_measure` (unavailable when it is not finite), `box` ([`bounds_record`] of the returned box), and
/// `history` with one list entry per iteration: `phase` (`exploration` or `consolidation`), `evaluations`
/// (evaluated rows), `purity` (acceptable fraction of the evaluated rows before trimming), and
/// `measure_before_trim` and `measure_after_trim` (unavailable when not finite). The keys equal those of
/// DesignOptPy.
///
/// Errors: `InvalidInput` (`box search record requires retained history`) when the run retained no history;
/// the errors of `postprocess_box`.
pub fn box_search_record(result: &BoxOptimizationResult) -> Result<Value> {
    let metrics = postprocess_box(result)?;
    let Some(history) = metrics.history else {
        return Err(invalid(
            "box search record requires retained history".into(),
        ));
    };
    Ok(object([
        (
            "termination_reason",
            Value::from(box_reason_text(result.termination_reason)),
        ),
        (
            "termination_reasons",
            Value::Array(
                result
                    .termination_reasons
                    .iter()
                    .map(|&reason| Value::from(box_reason_text(reason)))
                    .collect(),
            ),
        ),
        ("iterations", Value::from(result.n_iterations)),
        ("evaluated_rows", Value::from(result.evaluated_rows)),
        ("final_measure", finite_measure(Some(result.final_measure))),
        ("box", bounds_record(&result.candidate_box)),
        (
            "history",
            history_record(history.iter().map(|record| HistoryEntry {
                phase: record.phase,
                evaluations: record.evaluations,
                purity: record.purity_before_trim,
                measure_before_trim: Some(record.measure_before_trim),
                measure_after_trim: Some(record.measure_after_trim),
            })),
        ),
    ]))
}

/// Return the search record of a component search for the results file.
///
/// Input: a completed component search that retained its iterations (`ComponentSsoOptions::retain_iterations`).
/// The history comes from `designopt_sso::batch::postprocess_components`.
///
/// Output: the keys of [`box_search_record`] without `box`, plus `component_indices` (the zero-based design
/// variables of each component, for example `[[0, 2], [1]]`) and `component_measures` (one entry per
/// component: `final_component_measures[i].value`, unavailable when absent or not finite). When the initial
/// measurement was unavailable, `final_component_measures` is empty, and every component measure is
/// unavailable; the builder estimates no new measure. `final_measure` and the history measures are
/// unavailable when absent or not finite.
///
/// Errors: `InvalidInput` (`component search record requires retained iterations`) when the run retained no
/// iterations; the errors of `postprocess_components`.
pub fn component_search_record(result: &ComponentOptimizationResult) -> Result<Value> {
    let metrics = postprocess_components(result)?;
    let Some(history) = metrics.history else {
        return Err(invalid(
            "component search record requires retained iterations".into(),
        ));
    };
    let layout = &result.component_layout;
    let component_indices = layout
        .indices()
        .iter()
        .map(|indices| Value::Array(indices.iter().map(|&index| Value::from(index)).collect()))
        .collect();
    let component_measures = (0..layout.n_components())
        .map(|component| {
            finite_measure(
                result
                    .final_component_measures
                    .get(component)
                    .and_then(|estimate| estimate.value),
            )
        })
        .collect();
    Ok(object([
        (
            "termination_reason",
            Value::from(component_reason_text(result.termination_reason)),
        ),
        (
            "termination_reasons",
            Value::Array(
                result
                    .termination_reasons
                    .iter()
                    .map(|&reason| Value::from(component_reason_text(reason)))
                    .collect(),
            ),
        ),
        ("iterations", Value::from(result.n_iterations)),
        ("evaluated_rows", Value::from(result.evaluated_rows)),
        ("final_measure", finite_measure(result.final_measure)),
        ("component_indices", Value::Array(component_indices)),
        ("component_measures", Value::Array(component_measures)),
        (
            "history",
            history_record(history.iter().map(|record| HistoryEntry {
                phase: record.phase,
                evaluations: record.evaluations,
                purity: record.purity_before_trim,
                measure_before_trim: record.measure_before_trim,
                measure_after_trim: record.measure_after_trim,
            })),
        ),
    ]))
}

/// Return one comparison row as a results-file record.
///
/// Input: a comparison row. Output: an object with the keys `name`, `volume`, `reference_volume`,
/// `volume_ratio`, `purity`, and `validation_sample_count` (a JSON integer), and `useful_fraction` only when it
/// is available. Unavailable values are the unavailable tag.
pub fn comparison_record(row: &ReferenceComparison) -> Value {
    let mut record = Map::new();
    record.insert("name".into(), Value::from(row.name.as_str()));
    record.insert("volume".into(), optional_number(row.volume));
    record.insert(
        "reference_volume".into(),
        optional_number(row.reference_volume),
    );
    record.insert("volume_ratio".into(), optional_number(row.volume_ratio));
    record.insert("purity".into(), optional_number(row.purity));
    record.insert(
        "validation_sample_count".into(),
        Value::from(row.validation_sample_count),
    );
    if let Some(fraction) = row.useful_fraction {
        record.insert("useful_fraction".into(), number(fraction));
    }
    Value::Object(record)
}

/// Return replicate statistics as a results-file record.
///
/// Input: statistics from `descriptive_statistics` or `paired_difference_statistics`. Output: an object with
/// the keys `count` and `missing` (JSON integers) and `mean`, `sample_variance`, `standard_error`, `minimum`,
/// and `maximum`; an unavailable estimate is the unavailable tag.
pub fn statistics_record(statistics: &DescriptiveStatistics) -> Value {
    object([
        ("count", Value::from(statistics.count)),
        ("missing", Value::from(statistics.missing)),
        ("mean", optional_number(statistics.mean)),
        (
            "sample_variance",
            optional_number(statistics.sample_variance),
        ),
        ("standard_error", optional_number(statistics.standard_error)),
        ("minimum", optional_number(statistics.minimum)),
        ("maximum", optional_number(statistics.maximum)),
    ])
}

/// One iteration of a search history, shared by box and component searches.
struct HistoryEntry {
    /// Exploration or consolidation.
    phase: OptimizationPhase,
    /// Evaluated rows of the iteration.
    evaluations: usize,
    /// Acceptable fraction of the evaluated rows before trimming.
    purity: f64,
    /// Measure before trimming, or `None` when unavailable.
    measure_before_trim: Option<f64>,
    /// Measure after trimming, or `None` when unavailable.
    measure_after_trim: Option<f64>,
}

/// Return the per-iteration history lists of a search record.
///
/// Input: the iterations in order. Output: an object with the lists `phase`, `evaluations`, `purity`,
/// `measure_before_trim`, and `measure_after_trim`. A nonfinite or missing measure is unavailable; a NaN
/// purity keeps its nonfinite tag, as DesignOptPy writes it.
fn history_record(entries: impl Iterator<Item = HistoryEntry>) -> Value {
    let (mut phase, mut evaluations, mut purity, mut before, mut after) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for entry in entries {
        phase.push(Value::from(entry.phase.as_str()));
        evaluations.push(Value::from(entry.evaluations));
        purity.push(number(entry.purity));
        before.push(finite_measure(entry.measure_before_trim));
        after.push(finite_measure(entry.measure_after_trim));
    }
    object([
        ("phase", Value::Array(phase)),
        ("evaluations", Value::Array(evaluations)),
        ("purity", Value::Array(purity)),
        ("measure_before_trim", Value::Array(before)),
        ("measure_after_trim", Value::Array(after)),
    ])
}

/// Return a measure as a results-file value: the float when it is finite, otherwise the unavailable tag.
///
/// A missing, NaN, or infinite measure is unavailable evidence, the rule of DesignOptPy `_optional_measure`.
fn finite_measure(value: Option<f64>) -> Value {
    optional_number(value.filter(|measure| measure.is_finite()))
}

/// Return the text value of a box-search termination reason, such as `consolidation-complete`.
///
/// Input: a reason. Output: its hyphenated serialized name, which equals the DesignOptPy value that the lessons
/// print and save. The reasons derive kebab-case `Serialize` and have no `as_str`.
pub fn box_reason_text(reason: SsoTerminationReason) -> String {
    serialized_text(serde_json::to_value(reason)).unwrap_or_else(|| format!("{reason:?}"))
}

/// Return the text value of a component-search termination reason, such as `consolidation-complete`.
///
/// Input: a reason. Output: its hyphenated serialized name, which equals the DesignOptPy value.
pub fn component_reason_text(reason: ComponentTerminationReason) -> String {
    serialized_text(serde_json::to_value(reason)).unwrap_or_else(|| format!("{reason:?}"))
}

/// Return the text of a serialized unit variant, or `None` when the value is not text.
///
/// A unit variant with a derived `Serialize` always serializes to text, so the callers' fallback to the
/// `Debug` name is never reached.
fn serialized_text(serialized: serde_json::Result<Value>) -> Option<String> {
    serialized
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
}

/// Return a JSON object of the given entries.
fn object<const N: usize>(entries: [(&str, Value); N]) -> Value {
    Value::Object(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    )
}

/// Return an input error with `message`.
fn invalid(message: String) -> DesignOptError {
    DesignOptError::InvalidInput(message)
}
