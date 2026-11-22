//! Batch figure workflow: the per-run, comparison, and sensitivity figures of a box or component
//! SSO batch.
//!
//! Behavior: [`batch_box_metric_svgs`] and [`batch_component_metric_svgs`] take the declared batch
//! cases and the completed runs of `designopt_sso::batch`, select the figure families
//! ([`BatchPlotFamily`]) and the cases of [`BatchFigureOptions`], and return the figures as
//! [`NamedPlot`] values: the single-run views of each drawn run in the folder of its case
//! (`<case>/TotalMeasure`, ...), then the comparison views, then one sensitivity view per selection
//! (`OptionSensitivity/<option>/<reference>/Sensitivity`). Folder names pass through
//! `designopt_plotting::batch::export_component`. The functions write no file; a lesson saves each
//! figure with `out.write_svg(&format!("{}.svg", figure.name), &figure.plot)`.
//!
//! Theory: the figures draw the figure-free series of `batch_box_metric_series` and
//! `batch_component_metric_series`, so a figure shows exactly the prepared values. A run without
//! retained history has nothing to draw: it is left out and named in the comparison captions. The
//! sensitivity selections read the executed options of the runs, so an option effect that the
//! batch case limits removed does not appear. The figures describe observed runs; they do not
//! prove that a returned region is acceptable, and they do not isolate interacting option effects.
//! DesignOptPy `plot_batch_box_metrics` and `plot_batch_component_metrics` draw the same families.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::sso_figures::{box_metrics_history, component_metrics_history};
use designopt_core::{DesignOptError, Result};
use designopt_plotting::batch::{
    BatchFigureRun, BatchMeasureScale, BatchViewOptions, SensitivityPoint, SensitivityView,
    batch_comparison_svgs, batch_sensitivity_svg, export_component, identifier,
};
use designopt_plotting::{NamedPlot, SsoMetricOptions, SsoPhase, SsoRunHistory, sso_metric_views};
use designopt_sso::batch::{
    BatchBoxRun, BatchCase, BatchComponentRun, BatchConfiguration, BatchMetricSeriesResult,
    BatchPlotFamily, BatchSeriesStatus, BoxMeasureNormalization, BoxMeasureStage, BoxRunMetrics,
    OptionValues, batch_box_metric_series, batch_component_metric_series, sensitivity_selections,
};
use std::collections::BTreeSet;

/// Options of the batch figure workflow.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchFigureOptions {
    /// Print width and record cap of every view (see `BatchViewOptions`).
    pub view: BatchViewOptions,
    /// Figure families to draw; a repeated family draws once, and an empty list draws nothing.
    /// Default: individual, comparison, and sensitivity.
    pub plot_families: Vec<BatchPlotFamily>,
    /// Exact IDs of the cases to draw, in any order; `None` draws every case. The figures keep the
    /// case order. Default `None`.
    pub case_ids: Option<Vec<String>>,
}

impl Default for BatchFigureOptions {
    /// Full width, 100 000 records per view, every family, and every case.
    fn default() -> Self {
        Self {
            view: BatchViewOptions::default(),
            plot_families: BatchPlotFamily::ALL.to_vec(),
            case_ids: None,
        }
    }
}

/// Return an input error with a message.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Check the full batch before any figure: cases exist, one run per case, nonblank IDs, and IDs
/// that differ also after `to_lowercase`.
///
/// Errors (`InvalidInput`): `at least one batch case is required`; `cases and metrics must have
/// equal length`; `batch identifiers must be nonblank`; `cases must have unique IDs`.
fn check_batch(cases: &[BatchCase<BatchConfiguration>], runs: usize) -> Result<()> {
    if cases.is_empty() {
        return Err(invalid("at least one batch case is required"));
    }
    if cases.len() != runs {
        return Err(invalid("cases and metrics must have equal length"));
    }
    let blank = |text: &str| text.trim().is_empty();
    if cases
        .iter()
        .any(|case| blank(&case.id) || case.reference_id.as_deref().is_some_and(blank))
    {
        return Err(invalid("batch identifiers must be nonblank"));
    }
    // Two IDs that differ only in letter case would share one folder on a file system that
    // ignores letter case.
    let folded: BTreeSet<String> = cases.iter().map(|case| case.id.to_lowercase()).collect();
    if folded.len() != cases.len() {
        return Err(invalid("cases must have unique IDs"));
    }
    Ok(())
}

/// Return the selected families without repetition, in drawing order.
fn families(options: &BatchFigureOptions) -> Result<Vec<BatchPlotFamily>> {
    if options.view.max_points == 0 {
        return Err(invalid("max_points must be positive"));
    }
    Ok(BatchPlotFamily::ALL
        .into_iter()
        .filter(|family| options.plot_families.contains(family))
        .collect())
}

/// Return the case positions of the drawn runs: the selected cases whose series is not
/// `unavailable`, in case order.
fn drawn_positions(
    cases: &[BatchCase<BatchConfiguration>],
    series: &BatchMetricSeriesResult,
) -> Vec<usize> {
    series
        .series
        .iter()
        .filter(|item| item.status != BatchSeriesStatus::Unavailable)
        .filter_map(|item| cases.iter().position(|case| case.id == item.id))
        .collect()
}

/// Return the caption line that names the selected runs without retained history, the box run
/// first (`box run`), then the cases in case order; `None` when every run has a history.
fn omitted_note(series: &BatchMetricSeriesResult) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    if series
        .box_series
        .as_ref()
        .is_some_and(|item| item.status == BatchSeriesStatus::Unavailable)
    {
        names.push("box run".into());
    }
    names.extend(
        series
            .series
            .iter()
            .filter(|item| item.status == BatchSeriesStatus::Unavailable)
            .map(|item| identifier(&item.id)),
    );
    (!names.is_empty()).then(|| format!("omitted (no retained history): {}", names.join(", ")))
}

/// Return the last values of a history for a sensitivity point: measure before trimming (raw),
/// total evaluations, purity, and the finite growth rate of the first exploration iteration.
fn last_values(history: &SsoRunHistory) -> (f64, f64, f64, Option<f64>) {
    let last = |values: &[f64]| values.last().copied().unwrap_or(f64::NAN);
    let started = history
        .phase
        .iter()
        .position(|phase| *phase == SsoPhase::Exploration)
        .map(|index| history.growth_rate[index])
        .filter(|rate| rate.is_finite());
    (
        last(&history.measure_before_trim),
        history
            .cumulative_evaluations
            .last()
            .map_or(f64::NAN, |&count| count as f64),
        last(&history.purity),
        started,
    )
}

/// The parts of one batch that the figure steps share.
struct Prepared<'a> {
    /// Declared cases of the full batch.
    cases: &'a [BatchCase<BatchConfiguration>],
    /// Case positions of the drawn runs.
    drawn: Vec<usize>,
    /// Plot history of each drawn run, in the order of `drawn`.
    histories: Vec<SsoRunHistory>,
    /// Plot history of the drawn box run, if any.
    box_history: Option<SsoRunHistory>,
    /// Measure scale of the sensitivity views.
    scale: BatchMeasureScale,
    /// Measure scale of the comparison views: `scale` with the omitted-run line.
    comparison_scale: BatchMeasureScale,
}

/// Draw the selected families of one prepared batch, in the order per-run, comparison,
/// sensitivity.
fn draw(
    prepared: &Prepared<'_>,
    families: &[BatchPlotFamily],
    values: OptionValues<'_>,
    view: &BatchViewOptions,
) -> Result<Vec<NamedPlot>> {
    let cases = prepared.cases;
    let mut figures = Vec::new();
    if families.contains(&BatchPlotFamily::Individual) {
        let metric_options = SsoMetricOptions {
            column: view.column,
            max_points: view.max_points,
            ..SsoMetricOptions::default()
        };
        for (&index, history) in prepared.drawn.iter().zip(&prepared.histories) {
            let folder = export_component(&cases[index].id);
            for figure in sso_metric_views(history, &metric_options)? {
                figures.push(NamedPlot {
                    name: format!("{folder}/{}", figure.name),
                    plot: figure.plot,
                });
            }
        }
    }
    if prepared.drawn.is_empty() {
        return Ok(figures);
    }
    if families.contains(&BatchPlotFamily::Comparison) {
        let references: BTreeSet<&str> = prepared
            .drawn
            .iter()
            .filter_map(|&index| cases[index].reference_id.as_deref())
            .collect();
        let runs: Vec<BatchFigureRun<'_>> = prepared
            .drawn
            .iter()
            .zip(&prepared.histories)
            .map(|(&index, history)| {
                let case = &cases[index];
                BatchFigureRun {
                    id: &case.id,
                    family: case.reference_id.as_deref().unwrap_or(&case.id),
                    history,
                    is_reference: references.contains(case.id.as_str()),
                }
            })
            .collect();
        figures.extend(batch_comparison_svgs(
            &runs,
            prepared.box_history.as_ref(),
            &prepared.comparison_scale,
            view,
        )?);
    }
    if families.contains(&BatchPlotFamily::Sensitivity) {
        let drawn_cases: Vec<BatchCase<BatchConfiguration>> = prepared
            .drawn
            .iter()
            .map(|&index| cases[index].clone())
            .collect();
        for selection in sensitivity_selections(&drawn_cases, values)? {
            let value_of = |position: usize| -> f64 {
                selection
                    .related_indices
                    .iter()
                    .position(|&related| related == position)
                    .map_or(f64::NAN, |k| selection.related_values[k])
            };
            let point = |position: usize| -> SensitivityPoint {
                let (measure, evaluations, purity, started_rate) =
                    last_values(&prepared.histories[position]);
                SensitivityPoint {
                    option_value: value_of(position),
                    measure,
                    evaluations,
                    purity,
                    started_rate,
                }
            };
            let individual: Vec<SensitivityPoint> = selection
                .individual_indices
                .iter()
                .map(|&position| point(position))
                .collect();
            let others: Vec<SensitivityPoint> = selection
                .related_indices
                .iter()
                .filter(|position| !selection.individual_indices.contains(position))
                .map(|&position| point(position))
                .collect();
            let plot = batch_sensitivity_svg(
                &SensitivityView {
                    option_name: &selection.option_name,
                    reference_id: &selection.reference_id,
                    value_source: selection.value_source.as_str(),
                    reference: point(selection.reference_index),
                    individual: &individual,
                    others: &others,
                },
                &prepared.scale,
                view,
            )?;
            figures.push(NamedPlot {
                name: format!(
                    "OptionSensitivity/{}/{}/Sensitivity",
                    export_component(&selection.option_name),
                    export_component(&selection.reference_id)
                ),
                plot,
            });
        }
    }
    Ok(figures)
}

/// Return the comparison scale: the sensitivity scale with the omitted-run line at its end.
fn with_omitted(scale: &BatchMeasureScale, series: &BatchMetricSeriesResult) -> BatchMeasureScale {
    let mut comparison = scale.clone();
    comparison.notes.extend(omitted_note(series));
    comparison
}

/// Draw the per-run, comparison, and sensitivity figures of a box batch.
///
/// Inputs: `cases`, the declared batch cases (`BatchCase<BatchConfiguration>`, as the batch table
/// readers return them); `runs`, one completed run per case in case order, such as the results of
/// `iter_batch_box`; `options`, the families, the case selection, the print width, and the record
/// cap.
///
/// Output, in this order: for each drawn run and the individual family, the single-run views of
/// `designopt_plotting::sso_metric_views` named `<export_component(id)>/<view>` (the run metrics
/// hold no candidate boxes, so `IntervalBounds` is not drawn, as in DesignOptPy); the comparison
/// views of `designopt_plotting::batch::batch_comparison_svgs`; one sensitivity view per selection
/// of `sensitivity_selections` over the drawn cases, read from the executed options of their runs,
/// named `OptionSensitivity/<export_component(option)>/<export_component(reference ID)>/Sensitivity`.
/// A drawn run is a selected run whose series is not `unavailable`; a run without retained history
/// is left out and named in the comparison captions (`omitted (no retained history): <ID>, <ID>`).
/// Reference roles, families, and sensitivity groups are formed over the drawn runs. With no drawn
/// run, no comparison or sensitivity view is drawn; an empty family list draws nothing.
///
/// Errors (`InvalidInput`), in this order: `at least one batch case is required`; `cases and
/// metrics must have equal length`; `batch identifiers must be nonblank`; `cases must have unique
/// IDs` for IDs that repeat exactly or after `str::to_lowercase` (the folder-safety rule; DesignOptPy
/// uses `str.casefold`, which also maps `ß` to `ss`, so Rust accepts `STRASSE` and `straße`, whose
/// encoded folders differ anyway); `max_points must be positive`; the case-selection errors of
/// `batch_box_metric_series`; the errors of the history adapter, the selections, and the renderers.
pub fn batch_box_metric_svgs(
    cases: &[BatchCase<BatchConfiguration>],
    runs: &[BatchBoxRun],
    options: &BatchFigureOptions,
) -> Result<Vec<NamedPlot>> {
    check_batch(cases, runs.len())?;
    let families = families(options)?;
    let metrics: Vec<&BoxRunMetrics> = runs.iter().map(|run| &run.metrics).collect();
    let series = batch_box_metric_series(cases, &metrics, options.case_ids.as_deref())?;
    if families.is_empty() {
        return Ok(Vec::new());
    }
    let drawn = drawn_positions(cases, &series);
    let histories = drawn
        .iter()
        .map(|&index| box_metrics_history(&runs[index].metrics))
        .collect::<Result<Vec<_>>>()?;
    let scale = BatchMeasureScale::default();
    let prepared = Prepared {
        cases,
        comparison_scale: with_omitted(&scale, &series),
        scale,
        histories,
        box_history: None,
        drawn,
    };
    let executed: Vec<_> = prepared
        .drawn
        .iter()
        .map(|&index| runs[index].executed_options.clone())
        .collect();
    draw(
        &prepared,
        &families,
        OptionValues::ExecutedBox(&executed),
        &options.view,
    )
}

/// Draw the per-run, comparison, and sensitivity figures of a component batch.
///
/// Inputs: `cases`, `runs` (component runs, such as the results of `iter_batch_components`), and
/// `options` as in [`batch_box_metric_svgs`]; `box_run`, the metrics of a box run of the same
/// problem, drawn as a neutral dashed reference when it has a retained history; `normalization`,
/// the box measure that divides every measure (`BoxMeasureNormalization`: the explicit
/// `comparison`, else the last sampled box measure before trimming or the returned box measure).
///
/// Output: the figures of [`batch_box_metric_svgs`], with the measures divided by the box measure
/// when one applies: the labels `relative measure V / V_box`, the caption `V_box: <source>,
/// <value>` with the source `given box measure`, `last sampled box measure before trimming`, or
/// `returned box measure`, and a dashed guide `V = V_box` at 1. A box run without retained history
/// (possible with `comparison`) is left out and named `box run` in the comparison captions.
///
/// Errors: those of [`batch_box_metric_svgs`] and the normalization errors of
/// `batch_component_metric_series`.
pub fn batch_component_metric_svgs(
    cases: &[BatchCase<BatchConfiguration>],
    runs: &[BatchComponentRun],
    box_run: Option<&BoxRunMetrics>,
    normalization: &BoxMeasureNormalization,
    options: &BatchFigureOptions,
) -> Result<Vec<NamedPlot>> {
    check_batch(cases, runs.len())?;
    let families = families(options)?;
    let metrics: Vec<_> = runs.iter().map(|run| &run.metrics).collect();
    let series = batch_component_metric_series(
        cases,
        &metrics,
        box_run,
        normalization,
        options.case_ids.as_deref(),
    )?;
    if families.is_empty() {
        return Ok(Vec::new());
    }
    let drawn = drawn_positions(cases, &series);
    let histories = drawn
        .iter()
        .map(|&index| component_metrics_history(&runs[index].metrics))
        .collect::<Result<Vec<_>>>()?;
    let box_history = match (box_run, &series.box_series) {
        (Some(metrics), Some(item)) if item.status != BatchSeriesStatus::Unavailable => {
            Some(box_metrics_history(metrics)?)
        }
        _ => None,
    };
    let scale = match series.normalization {
        Some(divisor) => {
            let source = if normalization.comparison.is_some() {
                "given box measure"
            } else {
                match normalization.stage {
                    BoxMeasureStage::LastSampledBeforeTrim => {
                        "last sampled box measure before trimming"
                    }
                    BoxMeasureStage::FinalReturned => "returned box measure",
                }
            };
            BatchMeasureScale::relative(divisor, source)
        }
        None => BatchMeasureScale::default(),
    };
    let prepared = Prepared {
        cases,
        comparison_scale: with_omitted(&scale, &series),
        scale,
        histories,
        box_history,
        drawn,
    };
    let executed: Vec<_> = prepared
        .drawn
        .iter()
        .map(|&index| runs[index].executed_options.clone())
        .collect();
    draw(
        &prepared,
        &families,
        OptionValues::ExecutedComponent(&executed),
        &options.view,
    )
}
