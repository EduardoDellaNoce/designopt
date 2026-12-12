//! Conversion of stochastic solution space optimization (SSO) results into the plot inputs of
//! `designopt-plotting`, and assembly of the component-evolution figures.
//!
//! [`box_run_history`] and [`component_run_history`] convert a retained result into a
//! [`SsoRunHistory`] for [`designopt_plotting::sso_metric_views`] and
//! [`designopt_plotting::sso_comparison_views`]; [`box_metrics_history`] and
//! [`component_metrics_history`] convert precomputed run metrics. [`component_evolution`] draws
//! the initial, grown, and trimmed regions of chosen components and iterations with the evaluated
//! samples, and [`evolution_sample_classes`] holds the class rule of its samples.
//! [`region_slice`] classifies a whole candidate region on a grid over its plot envelope or over a
//! shared envelope, for the region figures of the studies: intervals of one coordinate, filled
//! triangles of two, and surfaces of three. [`region_outline_2d`] returns the outline polylines of
//! a two-coordinate region on the same kind of grid, for figures that overlay several regions as
//! lines on one axes. The library prints nothing; a lesson
//! prints [`ComponentEvolutionFigures::missing_evidence`] with `say!` and saves each
//! [`NamedPlot`] with `out.write_svg(&format!("{}.svg", view.name), &view.plot)`.
//!
//! Which retention options feed which view: `retain_history` (box) or `retain_iterations`
//! (component) keep the per-iteration metrics of every view; without them the history has no
//! iteration and no view is drawn. `save_candidate_box_before_trim` and
//! `save_candidate_box_after_trim` (box) keep the boxes of `IntervalBounds`. The evolution
//! figures need `retain_regions` (regions before and after trimming), `retain_samples`, and
//! `retain_evaluations` (acceptable labels).
//!
//! A run history is a plot input. It copies what the run recorded and certifies nothing
//! more; sampled purity remains an estimate, and an unavailable value stays NaN or `None`, never
//! zero. A region slice or outline is a sampled display of the classifier labels at grid nodes: a thin feature
//! between two nodes can be missed, so a figure does not certify the designs between nodes.
//!
//! Stage times: the run records a stage that did not run in an iteration as `None` and a measured
//! duration as `Some(seconds)`, also `Some(0.0)`. The history keeps each measured duration and
//! marks a stage that did not run with NaN. So a stage that never ran (such as `shape` of a
//! component run without a shape policy, or `leanness` without iteration leanness) has no finite
//! value, and the timing views leave it out.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_plotting::style::{BAD_COLOR, FigureColumn, GOOD_COLOR, nearest_shape_height};
use designopt_plotting::{
    AxesOptions, Camera3d, CandidatePlotOptions, CandidateSliceData, EvolutionLegend,
    EvolutionPanel, EvolutionRegion, EvolutionSampleClass, FieldLimits, FigureOptions,
    GrowthTarget, NamedPlot, RegionState, RegionStyle, SsoBoxBounds, SsoPhase, SsoRunHistory,
    SsoRunKind, SsoStage, StageTimeSeries, candidate_slice, component_evolution_legend_height,
    component_evolution_scene, component_evolution_svg, contours_2d, scene3d_svg, svg_grid,
};
use designopt_regions::{CandidateRegion, CornerRemovalRegion, Region};
use designopt_sso::batch::{
    BoxRunMetrics, ComponentRunMetrics, postprocess_box, postprocess_components,
};
use designopt_sso::components::{ComponentLayout, ComponentOptimizationResult};
use designopt_sso::{BoxOptimizationResult, IterationTimings, OptimizationPhase, RequirementSpace};
use ndarray::{Array2, ArrayView2};

/// Return an input error with a message.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Return the phase of a plot history.
fn phase(value: OptimizationPhase) -> SsoPhase {
    match value {
        OptimizationPhase::Exploration => SsoPhase::Exploration,
        OptimizationPhase::Consolidation => SsoPhase::Consolidation,
    }
}

/// Return the recorded seconds of one stage of an iteration, or NaN when the stage did not run.
///
/// `None` means that the stage did not run. The result is the recorded nonnegative seconds, a recorded zero
/// included, or NaN for `None`, the unavailable value of `StageTimeSeries::seconds`.
fn stage_seconds(timings: &IterationTimings, stage: SsoStage) -> f64 {
    let seconds = match stage {
        SsoStage::AdaptGrowthRate => timings.adapt_growth_rate,
        SsoStage::Grow => timings.grow,
        SsoStage::Generate => timings.generate,
        SsoStage::Evaluate => timings.evaluate,
        SsoStage::Label => timings.label,
        SsoStage::Count => timings.count,
        SsoStage::Shape => timings.shape,
        SsoStage::Prepare => timings.prepare,
        SsoStage::TrimmingOrder => timings.trimming_order,
        SsoStage::Trim => timings.trim,
        SsoStage::Leanness => timings.leanness,
        SsoStage::Measure => timings.measure,
        SsoStage::Convergence => timings.convergence,
    };
    seconds.unwrap_or(f64::NAN)
}

/// Return the stage series of the stage table of a run kind from per-iteration timings.
fn stage_series(kind: SsoRunKind, timings: &[&IterationTimings]) -> Vec<StageTimeSeries> {
    if timings.is_empty() {
        return Vec::new();
    }
    kind.time_stages()
        .iter()
        .map(|&stage| StageTimeSeries {
            stage,
            seconds: timings.iter().map(|t| stage_seconds(t, stage)).collect(),
        })
        .collect()
}

/// Return the display name of a zero-based design variable in the TeX markup of the figures: an italic "x" with
/// the one-based index as a subscript, such as `$x_{1}$` for index 0, as the Python figures write `$x_1$`.
pub fn variable_name(index: usize) -> String {
    format!("$x_{{{}}}$", index + 1)
}

/// Return the height of a figure of [`designopt_plotting::EvolutionPanel::grid_svg`] at the nearest figure shape.
///
/// Inputs: the first panel and the legend of the figure, which give the legend rows
/// ([`component_evolution_legend_height`] at the figure width), the panel count, the column count (positive), and
/// the figure width in pixels. The natural height holds the legend, then per row the panel title, a data area, and
/// the axis bands, then the notes of the legend and the count note. A data area of two coordinates is a square of the cell width less the axis
/// margins (at least 120 pixels); one of one coordinate is 200 pixels high. The result is the height of the figure
/// shape nearest to that natural height (`nearest_shape_height`), so every panel keeps about its natural size.
///
/// # Errors
///
/// The errors of [`component_evolution_legend_height`].
pub fn evolution_grid_height(
    first: &EvolutionPanel,
    legend: &EvolutionLegend,
    panels: usize,
    columns: usize,
    width: u32,
) -> Result<u32> {
    let legend_rows = component_evolution_legend_height(
        first,
        legend,
        &FigureOptions {
            width,
            ..FigureOptions::default()
        },
    )?;
    let rows = panels.div_ceil(columns.max(1)) as f64;
    let data = if first.axis_labels.len() == 1 {
        200.0
    } else {
        (f64::from(width) / columns.max(1) as f64 - 80.0).max(120.0)
    };
    // Notes: an estimate of the wrapped lines at an average glyph width of half the note size, each line 4 pixels
    // higher than the size. The shape rounding absorbs the error of the estimate.
    let size = FigureOptions::default().legend_font_size;
    let notes: f64 = legend
        .notes
        .iter()
        .flat_map(|note| note.split('\n'))
        .map(|line| {
            (0.5 * size * line.chars().count() as f64 / (f64::from(width) - 16.0))
                .ceil()
                .max(1.0)
        })
        .sum::<f64>()
        * (size + 4.0);
    // Bands: 16 pixels above the legend, a title band and the axis bands (77 pixels) per row, the notes, and the
    // count note.
    let natural = 16.0 + legend_rows + rows * (data + 77.0) + notes + 26.0;
    Ok(nearest_shape_height(width, natural))
}

/// Return a matrix with one row per iteration from rows of equal length, or an input error.
fn matrix(rows: &[Vec<f64>]) -> Result<Array2<f64>> {
    let columns = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.len() != columns) {
        return Err(invalid(
            "per-item metrics must have one value per item in every iteration",
        ));
    }
    Ok(Array2::from_shape_fn((rows.len(), columns), |(r, c)| {
        rows[r][c]
    }))
}

/// Return a per-iteration series with `None` as NaN, or `None` when every entry is `None`.
fn optional_series(values: impl Iterator<Item = Option<f64>> + Clone) -> Option<Vec<f64>> {
    values
        .clone()
        .any(|v| v.is_some())
        .then(|| values.map(|v| v.unwrap_or(f64::NAN)).collect())
}

/// Convert the run metrics of a box run into a plot history.
///
/// `metrics` comes from `postprocess_box`. The result is a box history with `box_bounds = None` and
/// `growth_target = Unrecorded`; metrics without history (`history == None`) give a history
/// without iterations. Unavailable values (`None`) become NaN or a `None` series; a final measure
/// that is not finite becomes `None`.
///
/// # Errors
///
/// `InvalidInput` for normalized interval sizes with different lengths in different iterations.
pub fn box_metrics_history(metrics: &BoxRunMetrics) -> Result<SsoRunHistory> {
    let Some(history) = &metrics.history else {
        return Ok(SsoRunHistory::default());
    };
    let interval = |rows: Vec<Vec<f64>>| -> Result<Option<Array2<f64>>> {
        if rows.is_empty() || rows.iter().all(Vec::is_empty) {
            return Ok(None);
        }
        matrix(&rows).map(Some)
    };
    let timings: Vec<&IterationTimings> = history.iter().map(|m| &m.timings).collect();
    Ok(SsoRunHistory {
        kind: SsoRunKind::Box,
        phase: history.iter().map(|m| phase(m.phase)).collect(),
        evaluations: history.iter().map(|m| m.evaluations).collect(),
        cumulative_evaluations: history.iter().map(|m| m.cumulative_evaluations).collect(),
        purity: history.iter().map(|m| m.purity_before_trim).collect(),
        measure_before_trim: history.iter().map(|m| m.measure_before_trim).collect(),
        measure_after_trim: history.iter().map(|m| m.measure_after_trim).collect(),
        normalized_measure: optional_series(
            history.iter().map(|m| m.normalized_measure_after_trim),
        ),
        normalized_measure_before_trim: optional_series(
            history.iter().map(|m| m.normalized_measure_before_trim),
        ),
        growth_rate: history
            .iter()
            .map(|m| m.growth_rate.unwrap_or(f64::NAN))
            .collect(),
        cumulative_time: history.iter().map(|m| m.cumulative_seconds).collect(),
        final_measure: metrics
            .final_measure
            .is_finite()
            .then_some(metrics.final_measure),
        is_using_requirement_spaces: metrics.is_using_requirement_spaces,
        number_good_designs: Some(history.iter().map(|m| m.good_count).collect()),
        number_acceptable_designs: Some(history.iter().map(|m| m.acceptable_count).collect()),
        number_useful_designs: Some(history.iter().map(|m| m.useful_count).collect()),
        number_acceptable_and_useful_designs: Some(history.iter().map(|m| m.joint_count).collect()),
        normalized_interval_size_before_trim: interval(
            history
                .iter()
                .map(|m| m.normalized_interval_size_before_trim.clone())
                .collect(),
        )?,
        normalized_interval_size_after_trim: interval(
            history
                .iter()
                .map(|m| m.normalized_interval_size_after_trim.clone())
                .collect(),
        )?,
        stage_times: stage_series(SsoRunKind::Box, &timings),
        time_elapsed_iteration: Some(timings.iter().map(|t| t.total).collect()),
        ..SsoRunHistory::default()
    })
}

/// Return the normalized candidate-box bounds of every record of a box result, or `None` when a
/// record lacks a box (see `save_candidate_box_before_trim` and `save_candidate_box_after_trim`)
/// or a design-space width is zero or not finite.
fn box_bounds(result: &BoxOptimizationResult) -> Option<SsoBoxBounds> {
    let lower = result.design_space.lower();
    let widths = result.design_space.lengths();
    if widths.iter().any(|w| !w.is_finite() || *w == 0.0) || result.iterations.is_empty() {
        return None;
    }
    let n = result.iterations.len();
    let d = lower.len();
    let mut bounds = [
        Array2::zeros((n, d)),
        Array2::zeros((n, d)),
        Array2::zeros((n, d)),
        Array2::zeros((n, d)),
    ];
    for (row, record) in result.iterations.iter().enumerate() {
        let before = record.candidate_box_before_trim.as_ref()?;
        let after = record.candidate_box_after_trim.as_ref()?;
        for j in 0..d {
            let normalize = |value: f64| (value - lower[j]) / widths[j];
            bounds[0][[row, j]] = normalize(before.lower()[j]);
            bounds[1][[row, j]] = normalize(before.upper()[j]);
            bounds[2][[row, j]] = normalize(after.lower()[j]);
            bounds[3][[row, j]] = normalize(after.upper()[j]);
        }
    }
    let [lower_before, upper_before, lower_after, upper_after] = bounds;
    Some(SsoBoxBounds {
        lower_before,
        upper_before,
        lower_after,
        upper_after,
    })
}

/// Return the growth target of a run: its target purity when it adapts its growth rate.
fn growth_target(adaptive: bool, target: f64) -> GrowthTarget {
    if adaptive {
        GrowthTarget::Purity(target)
    } else {
        GrowthTarget::NotAdapted
    }
}

/// Convert a box result into a plot history.
///
/// The result is the history of [`box_metrics_history`] of `postprocess_box`,
/// with the normalized candidate-box bounds of every record (`None` when a record lacks a box or a
/// design-space width is zero or not finite) and the growth target of the run options
/// (`Purity(target_accepted_fraction)` when `adaptive_growth`, else `NotAdapted`).
///
/// # Errors
///
/// The errors of `postprocess_box` and of [`box_metrics_history`].
pub fn box_run_history(result: &BoxOptimizationResult) -> Result<SsoRunHistory> {
    let metrics = postprocess_box(result)?;
    let mut history = box_metrics_history(&metrics)?;
    if history.iterations() > 0 {
        history.box_bounds =
            box_bounds(result).filter(|bounds| bounds.lower_after.nrows() == history.iterations());
        history.growth_target = growth_target(
            result.options.adaptive_growth,
            result.options.target_accepted_fraction,
        );
    }
    Ok(history)
}

/// Convert the run metrics of a component run into a plot history.
///
/// `metrics` comes from `postprocess_components`. The result is a component history with
/// `growth_target = Unrecorded`; metrics without history give a component history without
/// iterations. Raw component measures come from the measure estimates (`MeasureEstimate::value`);
/// every `None` becomes NaN, and a series whose every entry is `None` is `None`.
///
/// # Errors
///
/// `InvalidInput` for component measures with different counts in different iterations.
pub fn component_metrics_history(metrics: &ComponentRunMetrics) -> Result<SsoRunHistory> {
    let Some(history) = &metrics.history else {
        // The kind stays that of the run, so a comparison accepts the empty history among the
        // component runs and draws no curve for it.
        return Ok(SsoRunHistory {
            kind: SsoRunKind::Component,
            ..SsoRunHistory::default()
        });
    };
    let component_matrix = |rows: Vec<Vec<Option<f64>>>| -> Result<Option<Array2<f64>>> {
        if rows.iter().flatten().all(Option::is_none) {
            return Ok(None);
        }
        let values: Vec<Vec<f64>> = rows
            .into_iter()
            .map(|row| row.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
            .collect();
        matrix(&values).map(Some)
    };
    let timings: Vec<&IterationTimings> = history.iter().map(|m| &m.timings).collect();
    Ok(SsoRunHistory {
        kind: SsoRunKind::Component,
        phase: history.iter().map(|m| phase(m.phase)).collect(),
        evaluations: history.iter().map(|m| m.evaluations).collect(),
        cumulative_evaluations: history.iter().map(|m| m.cumulative_evaluations).collect(),
        purity: history.iter().map(|m| m.purity_before_trim).collect(),
        measure_before_trim: history
            .iter()
            .map(|m| m.measure_before_trim.unwrap_or(f64::NAN))
            .collect(),
        measure_after_trim: history
            .iter()
            .map(|m| m.measure_after_trim.unwrap_or(f64::NAN))
            .collect(),
        normalized_measure: optional_series(
            history.iter().map(|m| m.normalized_measure_after_trim),
        ),
        normalized_measure_before_trim: optional_series(
            history.iter().map(|m| m.normalized_measure_before_trim),
        ),
        growth_rate: history
            .iter()
            .map(|m| m.growth_rate.unwrap_or(f64::NAN))
            .collect(),
        cumulative_time: history.iter().map(|m| m.cumulative_seconds).collect(),
        final_measure: metrics.final_measure.filter(|v| v.is_finite()),
        is_using_requirement_spaces: metrics.is_using_requirement_spaces,
        number_good_designs: Some(history.iter().map(|m| m.good_count).collect()),
        number_acceptable_designs: Some(history.iter().map(|m| m.acceptable_count).collect()),
        number_useful_designs: Some(history.iter().map(|m| m.useful_count).collect()),
        number_acceptable_and_useful_designs: Some(history.iter().map(|m| m.joint_count).collect()),
        component_measure_before_trim: component_matrix(
            history
                .iter()
                .map(|m| m.measures_before.iter().map(|e| e.value).collect())
                .collect(),
        )?,
        component_measure_after_trim: component_matrix(
            history
                .iter()
                .map(|m| m.measures_after.iter().map(|e| e.value).collect())
                .collect(),
        )?,
        normalized_component_measure_before_trim: component_matrix(
            history
                .iter()
                .map(|m| m.normalized_component_measure_before_trim.clone())
                .collect(),
        )?,
        normalized_component_measure_after_trim: component_matrix(
            history
                .iter()
                .map(|m| m.normalized_component_measure_after_trim.clone())
                .collect(),
        )?,
        padding_ratio: Some(history.iter().map(|m| m.padding_ratio).collect()),
        stage_times: stage_series(SsoRunKind::Component, &timings),
        time_elapsed_iteration: Some(timings.iter().map(|t| t.total).collect()),
        ..SsoRunHistory::default()
    })
}

/// Convert a component result into a plot history.
///
/// The result is the history of [`component_metrics_history`] of `postprocess_components`, with the growth
/// target of the run options.
///
/// # Errors
///
/// The errors of `postprocess_components` and of [`component_metrics_history`].
pub fn component_run_history(result: &ComponentOptimizationResult) -> Result<SsoRunHistory> {
    let metrics = postprocess_components(result)?;
    let mut history = component_metrics_history(&metrics)?;
    if history.iterations() > 0 {
        history.growth_target = growth_target(
            result.options.adaptive_growth,
            result.options.target_accepted_fraction,
        );
    }
    Ok(history)
}

/// Layout of the evolution figures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvolutionLayout {
    /// One figure per component and iteration, ordered by component, then iteration.
    #[default]
    Separate,
    /// One figure per component with one panel per iteration (small multiples).
    Series,
}

impl EvolutionLayout {
    /// Return the interface name: `"separate"` or `"series"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Series => "series",
        }
    }

    /// Return the layout that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`
    /// for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["separate", "series"]) {
            Some("separate") => Some(Self::Separate),
            Some("series") => Some(Self::Series),
            _ => None,
        }
    }
}

/// What to do when a selected iteration lacks retained evidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MissingEvidencePolicy {
    /// Return an input error before any figure.
    #[default]
    Error,
    /// List the missing evidence and draw what exists.
    Partial,
}

impl MissingEvidencePolicy {
    /// Return the interface name: `"error"` or `"partial"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Partial => "partial",
        }
    }

    /// Return the policy that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`
    /// for another name.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["error", "partial"]) {
            Some("error") => Some(Self::Error),
            Some("partial") => Some(Self::Partial),
            _ => None,
        }
    }
}

/// Colors of one sample class: one color, or one color per sample of the class in sample order.
#[derive(Clone, Debug, PartialEq)]
pub enum PointColors {
    /// One color for every sample of the class.
    One([u8; 3]),
    /// One color per sample of the class, in sample order, in every drawn iteration.
    PerSample(Vec<[u8; 3]>),
}

/// Options of [`component_evolution`].
#[derive(Clone, Debug)]
pub struct ComponentEvolutionOptions {
    /// Unique zero-based components to draw, in this order; `None` draws all. Default `None`.
    pub component_indices: Option<Vec<usize>>,
    /// Unique zero-based retained iterations to draw, in this order; `None` draws all. Default `None`.
    pub iteration_indices: Option<Vec<usize>>,
    /// Write the titles: "component {j+1}, iteration k = {i+1}, {phase}" (separate) or
    /// "iteration k = {i+1}, {phase}" with "component {j+1}" in the legend title (series). Default true.
    pub plot_title: bool,
    /// Draw the legend of region states and sample classes. Default true.
    pub plot_legend: bool,
    /// One figure per component and iteration, or one per component. Default `Separate`.
    pub layout: EvolutionLayout,
    /// Positive maximum number of panel columns of a series; one coordinate uses one column. The columns share the
    /// 640-pixel column width, so a series takes at most the columns of [`MIN_SERIES_PANEL_WIDTH`] pixels or more
    /// (two). Default 2: six iterations then fill a 2 x 3 grid within the portrait shape.
    pub columns: usize,
    /// Labels by design variable; `None` gives [`variable_name`] (`$x_{1}$` for index 0). They must cover every selected
    /// coordinate. Default `None`.
    pub variable_names: Option<Vec<String>>,
    /// Draw the retained samples of each iteration. Default true.
    pub plot_evaluated_points: bool,
    /// What to do with missing retained evidence. Default `Error`.
    pub missing_evidence_policy: MissingEvidencePolicy,
    /// Colors of the acceptable samples. Default `One(GOOD_COLOR)`.
    pub acceptable_points_color: PointColors,
    /// Colors of the not acceptable samples. Default `One(BAD_COLOR)`.
    pub unacceptable_points_color: PointColors,
    /// Finite, positive marker area of the samples in square points. Default 8.
    pub scatter_point_size: f64,
    /// Style of the region at the start. Default `RegionStyle::initial()`.
    pub initial_options: RegionStyle,
    /// Style of the region after growth or before trimming. Default `RegionStyle::grown()`.
    pub grown_options: RegionStyle,
    /// Style of the region after trimming. Default `RegionStyle::trimmed()`.
    pub trimmed_options: RegionStyle,
    /// Grid controls of the region slices: `step_size`, `maximum_grid_points`, `membership_batch_size`, and the
    /// coarse-to-fine stride. Default `CandidatePlotOptions::default()`.
    pub grid: CandidatePlotOptions,
    /// The initial region of iteration `i` reuses the classified trimmed region of `i - 1` when
    /// both are drawn one after the other for one component. The region at the start of `i` is the retained
    /// trimmed region of `i - 1`, and `classify` is deterministic for native regions, so reuse saves classifier
    /// work and changes no geometry. Default true.
    pub reuse_trimmed_grid: bool,
    /// A separate three-coordinate figure adds three 2D slices below the surface view. Default true.
    pub slice_panels: bool,
}

impl Default for ComponentEvolutionOptions {
    /// Return the defaults that the field docs of [`ComponentEvolutionOptions`] state.
    fn default() -> Self {
        Self {
            component_indices: None,
            iteration_indices: None,
            plot_title: true,
            plot_legend: true,
            layout: EvolutionLayout::Separate,
            columns: 2,
            variable_names: None,
            plot_evaluated_points: true,
            missing_evidence_policy: MissingEvidencePolicy::Error,
            acceptable_points_color: PointColors::One(GOOD_COLOR),
            unacceptable_points_color: PointColors::One(BAD_COLOR),
            scatter_point_size: 8.0,
            initial_options: RegionStyle::initial(),
            grown_options: RegionStyle::grown(),
            trimmed_options: RegionStyle::trimmed(),
            grid: CandidatePlotOptions::default(),
            reuse_trimmed_grid: true,
            slice_panels: true,
        }
    }
}

/// The evolution figures and the evidence and work behind them.
#[derive(Clone, Debug)]
pub struct ComponentEvolutionFigures {
    /// Named figures: `Component{j}/Iteration{i}` (separate) or `Component{j}/Iterations`
    /// (series), zero-based.
    pub plots: Vec<NamedPlot>,
    /// Missing evidence of the partial policy: "iteration {i}: candidate regions" and
    /// "iteration {i}: samples and acceptable labels".
    pub missing_evidence: Vec<String>,
    /// Classifier rows of every drawn grid, summed.
    pub query_count: usize,
    /// Classifier calls of every drawn grid, summed.
    pub classification_batches: usize,
}

/// Return the class of each sample row of one iteration for one component.
///
/// `samples` holds the full design rows of the iteration; `is_acceptable` holds one label per row; `trimmed`
/// holds the regions after trimming, one per component (`None`: not retained); `component` is zero-based.
///
/// Acceptable rows are `Acceptable`. Without trimmed regions, the other rows are
/// `NotAcceptable`. Otherwise a not acceptable row is `OutsideTrimmed` when the trimmed region of
/// `component` does not contain its component columns, `ExcludedByOtherComponent` when that region
/// contains them but the trimmed region of another component does not contain that component's
/// columns, and `InsideEveryTrimmed` when every trimmed region contains them. Membership uses
/// `classify` of each region.
///
/// # Errors
///
/// `InvalidInput`: `samples must align with the design space`, `acceptable labels must
/// align with the samples`, `candidate regions must align with the component layout`, a component
/// outside the layout, and the classification errors of the regions.
pub fn evolution_sample_classes(
    samples: ArrayView2<'_, f64>,
    is_acceptable: &[bool],
    trimmed: Option<&[Region]>,
    layout: &ComponentLayout,
    component: usize,
) -> Result<Vec<EvolutionSampleClass>> {
    if samples.ncols() != layout.dimension() {
        return Err(invalid("samples must align with the design space"));
    }
    if is_acceptable.len() != samples.nrows() {
        return Err(invalid("acceptable labels must align with the samples"));
    }
    if component >= layout.n_components() {
        return Err(invalid("component index outside the component layout"));
    }
    let Some(regions) = trimmed else {
        return Ok(is_acceptable
            .iter()
            .map(|&a| {
                if a {
                    EvolutionSampleClass::Acceptable
                } else {
                    EvolutionSampleClass::NotAcceptable
                }
            })
            .collect());
    };
    if regions.len() != layout.n_components() {
        return Err(invalid(
            "candidate regions must align with the component layout",
        ));
    }
    let inside = |c: usize| -> Result<Vec<bool>> {
        let columns = &layout.indices()[c];
        let local = Array2::from_shape_fn((samples.nrows(), columns.len()), |(r, k)| {
            samples[[r, columns[k]]]
        });
        let classification = regions[c]
            .classify(local.view())
            .map_err(|error| invalid(error.to_string()))?;
        Ok(classification.is_inside.to_vec())
    };
    let here = inside(component)?;
    let mut every = here.clone();
    for c in (0..layout.n_components()).filter(|&c| c != component) {
        for (all, other) in every.iter_mut().zip(inside(c)?) {
            *all &= other;
        }
    }
    Ok((0..samples.nrows())
        .map(|r| {
            if is_acceptable[r] {
                EvolutionSampleClass::Acceptable
            } else if !here[r] {
                EvolutionSampleClass::OutsideTrimmed
            } else if every[r] {
                EvolutionSampleClass::InsideEveryTrimmed
            } else {
                EvolutionSampleClass::ExcludedByOtherComponent
            }
        })
        .collect())
}

/// Return the three-significant-digit text of a slice coordinate, with the four-digit rule and a
/// power of ten outside `[0.001, 10 000)`, as the SSO views write measures.
fn coordinate_text(value: f64) -> String {
    if value == 0.0 || (1e-3..1e4).contains(&value.abs()) {
        let rounded: f64 = format!("{value:.2e}").parse().unwrap_or(value);
        if value.abs() < 1e4 && rounded.abs() >= 1e3 {
            return format!("{rounded:.0}");
        }
        return format_general(value, 3);
    }
    let text = format!("{value:.2e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    format!("{mantissa} × 10^{exponent}")
}

/// Return the acceptability rule of a requirement space for the legend title.
fn acceptability_rule(space: RequirementSpace) -> &'static str {
    match space {
        RequirementSpace::Omega0 | RequirementSpace::Omega2 => {
            "meets every performance requirement"
        }
        RequirementSpace::Omega1 => "meets every performance and feasibility requirement",
        RequirementSpace::Omega3 => "meets every performance requirement, or is infeasible",
    }
}

/// Classify a whole candidate region on a grid and return the slice for a region figure.
///
/// Every coordinate of the region is displayed, so the slice shows the whole region,
/// not a cut through it. The grid covers `envelope`, or the plot envelope of the region
/// (`CandidateRegion::plot_envelope`) when `envelope` is `None`. Each axis has
/// `ceil(1 / step_size)` equal segments. The region's own `classify` labels every grid node and
/// gives the signed score that places the boundary between two nodes (`candidate_slice` with
/// `CandidatePlotOptions { step_size: Some(step_size), ..Default::default() }`). A
/// two-coordinate corner-removal region gets exact filled triangles instead: its edges lie on its
/// cut coordinates, so the outline has right angles at the cut anchors. A shared
/// envelope lets several regions use one grid and therefore one set of axes; it need not lie
/// inside the bounds of the region, because only fixed coordinates must, and this slice fixes
/// none.
///
/// `region` has one to three coordinates; `envelope` is `None` or a box of the region's dimension; `step_size` is
/// the grid step as a fraction of each envelope width, in `(0, 1]`.
///
/// The result is the slice (intervals for one coordinate, filled triangles for two, a closed surface for
/// three) with its classified grid rows (`query_count`) and classifier calls
/// (`classification_batches`). Draw it with `candidate_slice_svg` or `candidate_slice_scene`, or
/// draw the slices of several regions with `component_regions_svg`.
///
/// # Errors
///
/// `InvalidInput` for an envelope of another dimension, and the input errors of
/// `candidate_slice` (a step outside `(0, 1]`, a region of more than three coordinates, a grid
/// above two million nodes). `Evaluation` when the region cannot classify a grid row.
pub fn region_slice(
    region: &Region,
    envelope: Option<&DesignBox>,
    step_size: f64,
) -> Result<CandidateSliceData> {
    let plot = envelope.unwrap_or_else(|| region.plot_envelope());
    let dimension = region.bounds().dimension();
    if plot.dimension() != dimension {
        return Err(invalid(
            "region_slice envelope must have the dimension of the region",
        ));
    }
    // Every coordinate is displayed, so `candidate_slice` replaces each entry of the center.
    let displayed: Vec<usize> = (0..dimension).collect();
    let center: Vec<f64> = plot
        .lower()
        .iter()
        .zip(plot.upper())
        .map(|(lower, upper)| 0.5 * (lower + upper))
        .collect();
    // A corner-removal region is rectilinear: its edges lie on its cut coordinates. Its scores
    // are not affine across a cut, so an interpolated crossing can move by up to one grid step and
    // tilt a straight edge. Scores of -1 inside and +1 outside put every crossing halfway between
    // two nodes, so each edge stays straight, within half a grid step of the cut.
    let rectilinear = matches!(region, Region::CornerRemoval(_));
    let mut classifier = |rows: ArrayView2<'_, f64>| -> Result<(Vec<bool>, Vec<f64>)> {
        let classification = region.classify(rows).map_err(|error| {
            DesignOptError::Evaluation(format!("region classification failed: {error}"))
        })?;
        let scores = if rectilinear {
            classification
                .is_inside
                .iter()
                .map(|&inside| if inside { -1.0 } else { 1.0 })
                .collect()
        } else {
            classification.score.to_vec()
        };
        Ok((classification.is_inside.to_vec(), scores))
    };
    let mut slice = candidate_slice(
        region.bounds(),
        plot,
        &displayed,
        &center,
        &mut classifier,
        &CandidatePlotOptions {
            step_size: Some(step_size),
            ..CandidatePlotOptions::default()
        },
    )?;
    if let Region::CornerRemoval(corner) = region
        && dimension == 2
    {
        slice.filled_triangles = rectilinear_triangles(region, corner, plot)?;
    }
    Ok(slice)
}

/// Return the exact filled triangles of a two-coordinate corner-removal region inside `plot`.
///
/// A corner-removal region is the bounds box without open axis-aligned corners, so every edge
/// lies on a bound or on a cut-anchor coordinate. These coordinates split the box into cells that
/// lie wholly inside or wholly outside; the region classifies the center of each cell, and each
/// inside cell gives two triangles. Neighbor cells share their corner coordinates exactly, so
/// the outline of the triangles is the exact region boundary. Errors: `Evaluation` when the region
/// cannot classify a cell center.
fn rectilinear_triangles(
    region: &Region,
    corner: &CornerRemovalRegion,
    plot: &DesignBox,
) -> Result<Vec<[[f64; 2]; 3]>> {
    let bounds = region.bounds();
    let edges = |axis: usize| -> Vec<f64> {
        let low = bounds.lower()[axis].max(plot.lower()[axis]);
        let high = bounds.upper()[axis].min(plot.upper()[axis]);
        let mut values: Vec<f64> = corner
            .cuts()
            .iter()
            .map(|cut| cut.anchor()[axis])
            .filter(|&value| low < value && value < high)
            .chain([low, high])
            .collect();
        values.sort_by(f64::total_cmp);
        values.dedup();
        values
    };
    let (xs, ys) = (edges(0), edges(1));
    let cells: Vec<(usize, usize)> = (1..xs.len())
        .flat_map(|i| (1..ys.len()).map(move |j| (i, j)))
        .collect();
    let centers = Array2::from_shape_fn((cells.len(), 2), |(row, axis)| {
        let (i, j) = cells[row];
        if axis == 0 {
            0.5 * (xs[i - 1] + xs[i])
        } else {
            0.5 * (ys[j - 1] + ys[j])
        }
    });
    let inside = region.classify(centers.view()).map_err(|error| {
        DesignOptError::Evaluation(format!("region classification failed: {error}"))
    })?;
    let mut triangles = Vec::new();
    for (&(i, j), &is_inside) in cells.iter().zip(&inside.is_inside) {
        if is_inside {
            let (x0, x1, y0, y1) = (xs[i - 1], xs[i], ys[j - 1], ys[j]);
            triangles.push([[x0, y0], [x1, y0], [x1, y1]]);
            triangles.push([[x0, y0], [x1, y1], [x0, y1]]);
        }
    }
    Ok(triangles)
}

/// Return the outline of a two-coordinate candidate region as polylines, for figures that draw
/// regions as lines on [`designopt_plotting::diagnostic_svg`].
///
/// The function classifies a grid over the plot envelope of the region
/// (`CandidateRegion::plot_envelope`) with the region's own `classify`, in one call. Each axis has
/// `ceil(1 / step_size)` equal segments, so `ceil(1 / step_size) + 1` nodes, both envelope ends
/// included. One more node beyond each side gets the outside score `+1`, so a region that touches
/// its envelope still gets a closed outline. Before contouring, each score is made to agree with its
/// authoritative label, with the rule of `candidate_slice`: with `border = max(1, max |finite
/// score|)` and `tiny` the spacing of the next representable value above `border`, a score of the
/// wrong sign becomes `-tiny` (inside) or `+tiny` (outside), `+inf` becomes `border`, `-inf` becomes
/// `-border`, and an inside zero becomes `-tiny`. `contours_2d` then draws the level 0 of the scores,
/// and the function joins its segments into polylines by shared endpoints: two endpoints match when
/// each coordinate agrees within `1e-9` times the envelope width of that coordinate. A closed
/// outline repeats its first point last; a segment without a neighbor stays a two-point polyline.
///
/// The outline is the level-0 set of the piecewise-linear interpolant of the scores on the
/// grid triangles (marching triangles). The labels decide on which side of the outline a node lies,
/// so `contours_2d` needs scores with the sign of the labels and without infinities: it omits every
/// cell with a nonfinite corner and treats a zero as outside. For scores that are affine in the
/// coordinates, the outline lies within one grid step of the classifier boundary.
///
/// `region` has two coordinates; `step_size` is the grid step as a fraction of each envelope width, in `(0, 1]`.
/// The result holds the polylines in the coordinates of the region, in the order in which they were joined;
/// empty when no grid node lies inside, or when the envelope has zero or nonfinite width on an axis
/// (a region without area).
///
/// # Errors
///
/// `InvalidInput` for a step outside `(0, 1]`, a region of another dimension than two, and a
/// grid of more than one million nodes (the node limit of `FieldLimits::default`); `Evaluation` when
/// the region cannot classify the grid; the errors of `contours_2d`.
pub fn region_outline_2d(region: &Region, step_size: f64) -> Result<Vec<Vec<[f64; 2]>>> {
    if !step_size.is_finite() || !(step_size > 0.0 && step_size <= 1.0) {
        return Err(invalid("region_outline_2d step_size must lie in (0, 1]"));
    }
    if region.bounds().dimension() != 2 {
        return Err(invalid(
            "region_outline_2d needs a region of two coordinates",
        ));
    }
    let envelope = region.plot_envelope();
    let lower = [envelope.lower()[0], envelope.lower()[1]];
    let upper = [envelope.upper()[0], envelope.upper()[1]];
    let widths = [upper[0] - lower[0], upper[1] - lower[1]];
    if widths
        .iter()
        .any(|width| !width.is_finite() || *width <= 0.0)
    {
        return Ok(Vec::new());
    }
    // The grid of `candidate_slice`: ceil(1/step) segments per axis, and one padding node per side.
    // The node count is checked in floating point before the conversion to `usize`: a tiny step
    // gives a segment count above `usize::MAX`, which the conversion saturates, and the node
    // arithmetic would then overflow. Below the limit, the floating-point count is exact.
    let segments = (1.0 / step_size).ceil();
    let limits = FieldLimits::default();
    if (segments + 3.0) * (segments + 3.0) > limits.max_nodes as f64 {
        return Err(invalid(
            "region_outline_2d grid exceeds one million nodes; increase step_size",
        ));
    }
    let segments = segments as usize;
    let nodes = segments + 1;
    let padded = nodes + 2;
    let axis = |dimension: usize| -> Vec<f64> {
        let spacing = widths[dimension] / segments as f64;
        let mut coordinates = Vec::with_capacity(padded);
        coordinates.push(lower[dimension] - spacing);
        for node in 0..nodes {
            coordinates.push(if node == segments {
                upper[dimension]
            } else {
                lower[dimension] + node as f64 / segments as f64 * widths[dimension]
            });
        }
        coordinates.push(upper[dimension] + spacing);
        coordinates
    };
    let x = axis(0);
    let y = axis(1);
    // Classify the inner nodes in one call, row j of the second axis after row j - 1.
    let mut rows = Array2::zeros((nodes * nodes, 2));
    for j in 0..nodes {
        for i in 0..nodes {
            rows[(j * nodes + i, 0)] = x[i + 1];
            rows[(j * nodes + i, 1)] = y[j + 1];
        }
    }
    let classification = region.classify(rows.view()).map_err(|error| {
        DesignOptError::Evaluation(format!("region classification failed: {error}"))
    })?;
    // Make the scores agree with the labels; the padding nodes are outside with score +1.
    let border = classification
        .score
        .iter()
        .filter(|value| value.is_finite())
        .fold(1.0_f64, |largest, value| largest.max(value.abs()));
    let next = f64::from_bits(border.to_bits() + 1);
    let tiny = if next.is_finite() {
        next - border
    } else {
        border - f64::from_bits(border.to_bits() - 1)
    };
    let mut scores = Array2::from_elem((padded, padded), 1.0);
    for j in 0..nodes {
        for i in 0..nodes {
            let index = j * nodes + i;
            let inside = classification.is_inside[index];
            let score = classification.score[index];
            let consistent = if inside { score <= 0.0 } else { score > 0.0 };
            let value = match (consistent, inside) {
                (true, _) => score,
                (false, true) => -tiny,
                (false, false) => tiny,
            };
            scores[(j + 1, i + 1)] = if value == f64::INFINITY {
                border
            } else if value == f64::NEG_INFINITY {
                -border
            } else if value == 0.0 {
                -tiny
            } else {
                value
            };
        }
    }
    let contours = contours_2d(&x, &y, scores.view(), &[0.0], &limits)?;
    let segments: Vec<[[f64; 2]; 2]> = contours
        .segments
        .iter()
        .map(|segment| segment.points)
        .collect();
    Ok(chain_segments(
        &segments,
        [1e-9 * widths[0], 1e-9 * widths[1]],
    ))
}

/// Join line segments into polylines by shared endpoints.
///
/// `tolerance` is the largest difference of each coordinate at which two endpoints match. Each polyline starts at
/// the first unused segment and is
/// extended at its end, then at its start, until no unused segment matches. A closed polyline ends at
/// its first point. A segment whose two endpoints match has no visible length: a crossing next to a
/// grid node gives one on each triangle edge at that node. It is left out, because it would match the
/// neighbors of that node in any direction and split the outline. The search is quadratic in the
/// segment count, which suits figure outlines.
fn chain_segments(segments: &[[[f64; 2]; 2]], tolerance: [f64; 2]) -> Vec<Vec<[f64; 2]>> {
    let matches = |first: [f64; 2], second: [f64; 2]| {
        (first[0] - second[0]).abs() <= tolerance[0] && (first[1] - second[1]).abs() <= tolerance[1]
    };
    let mut used: Vec<bool> = segments
        .iter()
        .map(|pair| matches(pair[0], pair[1]))
        .collect();
    let mut polylines = Vec::new();
    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut line = std::collections::VecDeque::from(segments[start].to_vec());
        // Extend at the end, then at the start. A closed line stops at its first point.
        for at_end in [true, false] {
            loop {
                let first = line[0];
                let last = line[line.len() - 1];
                if line.len() > 2 && matches(first, last) {
                    break;
                }
                let tip = if at_end { last } else { first };
                let Some((index, far)) = segments.iter().enumerate().find_map(|(index, pair)| {
                    if used[index] {
                        None
                    } else if matches(pair[0], tip) {
                        Some((index, pair[1]))
                    } else if matches(pair[1], tip) {
                        Some((index, pair[0]))
                    } else {
                        None
                    }
                }) else {
                    break;
                };
                used[index] = true;
                if at_end {
                    line.push_back(far);
                } else {
                    line.push_front(far);
                }
            }
        }
        // A closed line repeats its first point exactly, not the rounded copy of the last cell.
        let first = line[0];
        let last = line.len() - 1;
        if last > 1 && matches(first, line[last]) {
            line[last] = first;
        }
        polylines.push(line.into_iter().collect());
    }
    polylines
}

/// Classify one region of an evolution figure on the slice grid and return the slice, adding the
/// classifier work.
///
/// The fixed local values are `None` for the center of the plot envelope. The slice covers the region's plot
/// envelope. Returns the input errors of `candidate_slice`, and a classification error as an input error.
fn evolution_region_slice(
    region: &Region,
    displayed: &[usize],
    fixed: Option<&[f64]>,
    grid: &CandidatePlotOptions,
    work: &mut (usize, usize),
) -> Result<CandidateSliceData> {
    let envelope = region.plot_envelope();
    let center: Vec<f64> = match fixed {
        Some(values) => values.to_vec(),
        None => envelope
            .lower()
            .iter()
            .zip(envelope.upper())
            .map(|(l, u)| 0.5 * (l + u))
            .collect(),
    };
    let mut classifier = |rows: ArrayView2<'_, f64>| -> Result<(Vec<bool>, Vec<f64>)> {
        let classification = region
            .classify(rows)
            .map_err(|error| invalid(error.to_string()))?;
        Ok((
            classification.is_inside.to_vec(),
            classification.score.to_vec(),
        ))
    };
    let slice = candidate_slice(
        region.bounds(),
        envelope,
        displayed,
        &center,
        &mut classifier,
        grid,
    )?;
    work.0 += slice.query_count;
    work.1 += slice.classification_batches;
    Ok(slice)
}

/// Return the evidence entries that a selected iteration lacks.
fn missing_entries(
    result: &ComponentOptimizationResult,
    iteration: usize,
    samples: bool,
) -> Vec<String> {
    let record = &result.iterations[iteration];
    let mut entries = Vec::new();
    let previous = iteration
        .checked_sub(1)
        .is_none_or(|p| result.iterations[p].regions_after.is_some());
    if record.regions_before.is_none() || record.regions_after.is_none() || !previous {
        entries.push(format!("iteration {iteration}: candidate regions"));
    }
    if samples && (record.samples.is_none() || record.labels.is_none()) {
        entries.push(format!(
            "iteration {iteration}: samples and acceptable labels"
        ));
    }
    entries
}

/// Return unique valid indices below `count`, or the input error of `name`.
fn selected(indices: &Option<Vec<usize>>, count: usize, name: &str) -> Result<Vec<usize>> {
    match indices {
        None => Ok((0..count).collect()),
        Some(values) => {
            let mut seen = std::collections::BTreeSet::new();
            if values.iter().any(|&v| v >= count || !seen.insert(v)) {
                return Err(invalid(format!(
                    "{name} must contain unique valid zero-based indices"
                )));
            }
            Ok(values.clone())
        }
    }
}

/// Return the colors of the samples of one class set from a color option, or an input error when
/// a sequence does not hold one color per sample of the class.
fn class_colors(colors: &PointColors, count: usize) -> Result<Vec<[u8; 3]>> {
    match colors {
        PointColors::One(color) => Ok(vec![*color; count]),
        PointColors::PerSample(sequence) if sequence.len() == count => Ok(sequence.clone()),
        PointColors::PerSample(_) => Err(invalid(
            "a point color sequence needs one color per sample of its class",
        )),
    }
}

/// Draw the region evolution of chosen components and iterations of a component run.
///
/// `result` needs retained regions, samples, and labels (the [module](self) lists the retention options).
/// The result holds the figures, named `Component{j}/Iteration{i}` (separate, by component then
/// iteration) or `Component{j}/Iterations` (series); the missing evidence of the partial policy;
/// and the classifier rows and calls of every drawn grid. Each region state is drawn when its own
/// retained regions exist: the region at the start needs `regions_after` of iteration `i - 1`,
/// the grown or before-trim region `regions_before` of `i`, and the trimmed region
/// `regions_after` of `i`. Under the partial policy, a state without regions is left out and the
/// other states are drawn. Each region of a `d`-coordinate component is classified on a grid over its plot
/// envelope by `candidate_slice` with the region's own `classify`, apart from the reuse of
/// [`ComponentEvolutionOptions::reuse_trimmed_grid`].
///
/// One and two coordinates draw [`component_evolution_svg`] panels. A series draws them as one figure of
/// [`EvolutionPanel::grid_svg`] with `columns` panels per row (one column for one coordinate), one legend above the
/// grid, and the height of [`evolution_grid_height`] at the full column width of 640 pixels.
/// Three coordinates draw [`component_evolution_scene`] with each axis normalized separately, so the design-space
/// box is a cube. A scene draws no region at the start (a surface has no outline-only form), so that region is not
/// classified for three coordinates. In a three-coordinate series, the scene that carries the legend grows by the
/// height of its legend, so its plot keeps the size of the other panels. A series names the region before
/// trimming with one key, and a one-coordinate legend lists only the sample classes. A separate three-coordinate figure adds three
/// slice panels: panel `p` fixes local coordinate `2 - p` at the center of the box around the trimmed region (its
/// membership box, else its bounds; the grown region without a trimmed one), draws the grown and trimmed slices,
/// and the samples within ±0.05 of the design range of that coordinate, with grid step 0.004 when
/// `grid.step_size` is `None`. The function prints nothing.
///
/// # Errors
///
/// `InvalidInput`, all before any classification: `columns must be positive`,
/// `scatter_point_size must be finite and positive`, `component_indices must contain unique valid
/// zero-based indices`, `iteration_indices must contain unique valid zero-based indices`,
/// `component evolution plotting supports one to three dimensions`, `variable_names must cover
/// the selected component dimensions`, `candidate regions must align with the component layout`,
/// `samples must align with the design space`, `acceptable labels must align with the samples`,
/// `a point color sequence needs one color per sample of its class`, `a series figure holds at
/// most 64 iterations; select them with iteration_indices`, the region-style validation, and,
/// under the error policy, `missing retained evidence: ` with the entries joined by "; ". The
/// plotting and classification errors follow.
pub fn component_evolution(
    result: &ComponentOptimizationResult,
    options: &ComponentEvolutionOptions,
) -> Result<ComponentEvolutionFigures> {
    if options.columns == 0 {
        return Err(invalid("columns must be positive"));
    }
    if !(options.scatter_point_size.is_finite() && options.scatter_point_size > 0.0) {
        return Err(invalid("scatter_point_size must be finite and positive"));
    }
    let layout = &result.component_layout;
    let components = selected(
        &options.component_indices,
        layout.n_components(),
        "component_indices",
    )?;
    let iterations = selected(
        &options.iteration_indices,
        result.iterations.len(),
        "iteration_indices",
    )?;
    for &j in &components {
        if !(1..=3).contains(&layout.indices()[j].len()) {
            return Err(invalid(
                "component evolution plotting supports one to three dimensions",
            ));
        }
    }
    let names: Vec<String> = match &options.variable_names {
        Some(names) => {
            if components
                .iter()
                .flat_map(|&j| layout.indices()[j].iter())
                .any(|&index| index >= names.len())
            {
                return Err(invalid(
                    "variable_names must cover the selected component dimensions",
                ));
            }
            names.clone()
        }
        None => (0..layout.dimension()).map(variable_name).collect(),
    };
    if options.layout == EvolutionLayout::Series && iterations.len() > 64 {
        return Err(invalid(
            "a series figure holds at most 64 iterations; select them with iteration_indices",
        ));
    }
    // Every selected record is validated, and missing evidence collected, before any figure.
    let mut missing = Vec::new();
    for &i in &iterations {
        let record = &result.iterations[i];
        for regions in [&record.regions_before, &record.regions_after]
            .into_iter()
            .flatten()
        {
            if regions.len() != layout.n_components() {
                return Err(invalid(
                    "candidate regions must align with the component layout",
                ));
            }
        }
        if let Some(samples) = &record.samples {
            if samples.ncols() != layout.dimension() {
                return Err(invalid("samples must align with the design space"));
            }
            if let Some(labels) = &record.labels
                && labels.is_acceptable.len() != samples.nrows()
            {
                return Err(invalid("acceptable labels must align with the samples"));
            }
            if options.plot_evaluated_points
                && let Some(labels) = &record.labels
            {
                let acceptable = labels.is_acceptable.iter().filter(|&&a| a).count();
                class_colors(&options.acceptable_points_color, acceptable)?;
                class_colors(
                    &options.unacceptable_points_color,
                    samples.nrows() - acceptable,
                )?;
            }
        }
        missing.extend(missing_entries(result, i, options.plot_evaluated_points));
    }
    if !missing.is_empty()
        && !components.is_empty()
        && options.missing_evidence_policy == MissingEvidencePolicy::Error
    {
        return Err(invalid(format!(
            "missing retained evidence: {}",
            missing.join("; ")
        )));
    }
    let title_rule = format!(
        "acceptable (the label that drives trimming): {}",
        acceptability_rule(result.options.requirement_space)
    );
    let mut figures = ComponentEvolutionFigures {
        plots: Vec::new(),
        missing_evidence: missing,
        query_count: 0,
        classification_batches: 0,
    };
    let mut work = (0usize, 0usize);
    for &j in &components {
        let columns = &layout.indices()[j];
        let d = columns.len();
        let displayed: Vec<usize> = (0..d).collect();
        let limits: Vec<[f64; 2]> = columns
            .iter()
            .map(|&c| {
                [
                    result.design_space.lower()[c],
                    result.design_space.upper()[c],
                ]
            })
            .collect();
        let labels: Vec<String> = columns.iter().map(|&c| names[c].clone()).collect();
        let mut previous: Option<(usize, CandidateSliceData)> = None;
        let mut panels: Vec<(usize, EvolutionPanel)> = Vec::new();
        for &i in &iterations {
            let record = &result.iterations[i];
            let mut regions = Vec::new();
            // Each region state is drawn when its own retained regions exist, so the partial
            // policy keeps every available state when another state lacks its regions. A 3D
            // scene draws no region at the start (a surface has no outline-only form), so that
            // state is not classified for three coordinates.
            let start = i
                .checked_sub(1)
                .filter(|_| d < 3)
                .and_then(|p| result.iterations[p].regions_after.as_ref());
            if let Some(start) = start {
                let initial_slice = match &previous {
                    Some((p, slice)) if *p + 1 == i && options.reuse_trimmed_grid => slice.clone(),
                    _ => evolution_region_slice(
                        &start[j],
                        &displayed,
                        None,
                        &options.grid,
                        &mut work,
                    )?,
                };
                regions.push(EvolutionRegion {
                    state: RegionState::Initial,
                    slice: initial_slice,
                    style: options.initial_options.clone(),
                });
            }
            if let Some(before) = &record.regions_before {
                regions.push(EvolutionRegion {
                    state: match record.phase {
                        OptimizationPhase::Exploration => RegionState::Grown,
                        OptimizationPhase::Consolidation => RegionState::BeforeTrim,
                    },
                    slice: evolution_region_slice(
                        &before[j],
                        &displayed,
                        None,
                        &options.grid,
                        &mut work,
                    )?,
                    style: options.grown_options.clone(),
                });
            }
            let mut trimmed_slice = None;
            if let Some(after) = &record.regions_after {
                let trimmed =
                    evolution_region_slice(&after[j], &displayed, None, &options.grid, &mut work)?;
                trimmed_slice = Some(trimmed.clone());
                regions.push(EvolutionRegion {
                    state: RegionState::Trimmed,
                    slice: trimmed,
                    style: options.trimmed_options.clone(),
                });
            }
            previous = trimmed_slice.map(|slice| (i, slice));
            let (points, classes, colors) = match (&record.samples, &record.labels) {
                (Some(samples), Some(sample_labels)) if options.plot_evaluated_points => {
                    let acceptable = sample_labels.is_acceptable.to_vec();
                    let trimmed = record.regions_after.as_deref();
                    let classes =
                        evolution_sample_classes(samples.view(), &acceptable, trimmed, layout, j)?;
                    let good = acceptable.iter().filter(|&&a| a).count();
                    let mut good_colors =
                        class_colors(&options.acceptable_points_color, good)?.into_iter();
                    let mut bad_colors =
                        class_colors(&options.unacceptable_points_color, acceptable.len() - good)?
                            .into_iter();
                    let colors: Vec<[u8; 3]> = acceptable
                        .iter()
                        .map(|&a| {
                            if a {
                                good_colors.next().unwrap_or(GOOD_COLOR)
                            } else {
                                bad_colors.next().unwrap_or(BAD_COLOR)
                            }
                        })
                        .collect();
                    let points = Array2::from_shape_fn((samples.nrows(), d), |(r, k)| {
                        samples[[r, columns[k]]]
                    });
                    (points, classes, colors)
                }
                _ => (Array2::zeros((0, d)), Vec::new(), Vec::new()),
            };
            let phase_name = match record.phase {
                OptimizationPhase::Exploration => "exploration",
                OptimizationPhase::Consolidation => "consolidation",
            };
            let title = if !options.plot_title {
                String::new()
            } else if options.layout == EvolutionLayout::Series {
                format!("iteration k = {}, {phase_name}", i + 1)
            } else {
                format!("component {}, iteration k = {}, {phase_name}", j + 1, i + 1)
            };
            panels.push((
                i,
                EvolutionPanel {
                    title,
                    axis_labels: labels.clone(),
                    limits: limits.clone(),
                    regions,
                    sample_points: points,
                    sample_classes: classes,
                    sample_colors: colors,
                    point_size: options.scatter_point_size,
                    phase: phase(record.phase),
                    first_iteration: i == 0,
                },
            ));
        }
        match options.layout {
            EvolutionLayout::Separate => {
                for (i, panel) in &panels {
                    let legend = EvolutionLegend {
                        show: options.plot_legend,
                        title: title_rule.clone(),
                        states: None,
                        classes: None,
                        region_labels: Vec::new(),
                        class_labels: Vec::new(),
                        notes: Vec::new(),
                    };
                    let plot = draw_separate(result, panel, &legend, options, (j, *i), &mut work)?;
                    figures.plots.push(NamedPlot {
                        name: format!("Component{j}/Iteration{i}"),
                        plot,
                    });
                }
            }
            EvolutionLayout::Series => {
                if panels.is_empty() {
                    continue;
                }
                let mut states: Vec<RegionState> = Vec::new();
                let mut classes: Vec<EvolutionSampleClass> = Vec::new();
                for (_, panel) in &panels {
                    for region in &panel.regions {
                        if !states.contains(&region.state) {
                            states.push(region.state);
                        }
                    }
                    for class in &panel.sample_classes {
                        if !classes.contains(class) {
                            classes.push(*class);
                        }
                    }
                }
                states.sort_by_key(|s| match s {
                    RegionState::Initial => 0,
                    RegionState::Grown => 1,
                    RegionState::BeforeTrim => 2,
                    RegionState::Trimmed => 3,
                });
                classes.sort_by_key(|c| {
                    EvolutionSampleClass::ALL
                        .iter()
                        .position(|a| a == c)
                        .unwrap_or(0)
                });
                // A 3D legend writes each title line as one legend entry, and a narrow panel
                // holds no long entry: the title names the component, then the acceptability
                // rule broken after its first colon.
                let series_title = if d == 3 {
                    format!(
                        "component {}\n{}",
                        j + 1,
                        title_rule.replacen(": ", ":\n", 1)
                    )
                } else {
                    // Every panel spans the design space, so a region that reaches the frame is cut
                    // at a design-space bound.
                    format!(
                        "component {} (panels span the design space)
{title_rule}",
                        j + 1
                    )
                };
                // Entries of a 3D series legend: one per title line, one per line of each key (a
                // label with a line break takes two), and two drawing notes. A series names the
                // region before trimming with one key, so the grown and the before-trim state
                // count once.
                let mut region_labels: Vec<&str> = Vec::new();
                for state in &states {
                    let label = match state {
                        RegionState::Grown | RegionState::BeforeTrim => {
                            RegionState::BeforeTrim.label()
                        }
                        other => other.label(),
                    };
                    if !region_labels.contains(&label) {
                        region_labels.push(label);
                    }
                }
                let key_lines: usize = region_labels
                    .iter()
                    .map(|label| label.lines().count())
                    .chain(classes.iter().map(|class| class.label().lines().count()))
                    .sum();
                let scene_rows = series_title.lines().count() + key_lines + 2;
                let legend_of = |index: usize| EvolutionLegend {
                    show: options.plot_legend && index == 0,
                    title: series_title.clone(),
                    states: Some(states.clone()),
                    classes: Some(classes.clone()),
                    region_labels: Vec::new(),
                    class_labels: Vec::new(),
                    notes: Vec::new(),
                };
                // The option is a maximum: the columns share the full column width, and each keeps
                // at least the smallest panel width.
                let fitting = (FigureColumn::Full.width() / MIN_SERIES_PANEL_WIDTH) as usize;
                let columns = if d == 1 {
                    1
                } else {
                    options.columns.min(panels.len()).min(fitting)
                };
                if d <= 2 {
                    // One legend above the grid; every panel keeps one size, and the figure takes
                    // the nearest figure shape.
                    let drawn: Vec<EvolutionPanel> =
                        panels.iter().map(|(_, panel)| panel.clone()).collect();
                    let legend = legend_of(0);
                    let width = FigureColumn::Full.width();
                    let height =
                        evolution_grid_height(&drawn[0], &legend, drawn.len(), columns, width)?;
                    figures.plots.push(NamedPlot {
                        name: format!("Component{j}/Iterations"),
                        plot: EvolutionPanel::grid_svg(
                            &drawn,
                            columns,
                            &legend,
                            &FigureOptions {
                                width,
                                height,
                                ..FigureOptions::default()
                            },
                        )?,
                    });
                    continue;
                }
                let mut plots = Vec::new();
                for (index, (_, panel)) in panels.iter().enumerate() {
                    let legend = legend_of(index);
                    // The scene panel that carries the legend grows by 21 pixels (one scene
                    // legend row) per legend entry line.
                    let extra = if legend.show {
                        21 * scene_rows as u32
                    } else {
                        0
                    };
                    // The scene carries the panel title, which the renderer writes as the
                    // plot title.
                    let scene = component_evolution_scene(panel, &legend)?;
                    plots.push(scene3d_svg(
                        &scene,
                        &camera(&labels),
                        &size(FigureColumn::Full.width() / columns as u32, 300 + extra),
                        &AxesOptions::default(),
                    )?);
                }
                figures.plots.push(NamedPlot {
                    name: format!("Component{j}/Iterations"),
                    plot: svg_grid(&plots, columns)?,
                });
            }
        }
    }
    figures.query_count = work.0;
    figures.classification_batches = work.1;
    Ok(figures)
}

/// Smallest panel width in pixels of a series grid: the smallest figure width of
/// `FigureOptions::validate`, which a 3-D scene panel needs.
pub const MIN_SERIES_PANEL_WIDTH: u32 = 240;

/// Return figure options of a size in pixels.
fn size(width: u32, height: u32) -> FigureOptions {
    FigureOptions {
        width,
        height,
        ..FigureOptions::default()
    }
}

/// Return the camera of a three-coordinate component with its axis labels. Each axis is
/// normalized separately, so the design-space box is a cube also for unequal coordinate ranges,
/// as a two-coordinate panel is square; the ticks keep the design-variable units.
fn camera(labels: &[String]) -> Camera3d {
    Camera3d {
        normalize_axes: true,
        axis_labels: [labels[0].clone(), labels[1].clone(), labels[2].clone()],
        ..Camera3d::default()
    }
}

/// Draw one separate evolution figure: a panel of one or two coordinates, or a 3D scene with its
/// optional slice panels.
fn draw_separate(
    result: &ComponentOptimizationResult,
    panel: &EvolutionPanel,
    legend: &EvolutionLegend,
    options: &ComponentEvolutionOptions,
    (component, iteration): (usize, usize),
    work: &mut (usize, usize),
) -> Result<designopt_plotting::SvgPlot> {
    let d = panel.axis_labels.len();
    match d {
        1 => component_evolution_svg(panel, legend, &size(780, 490)),
        2 => {
            let height = if options.plot_legend { 660 } else { 530 };
            component_evolution_svg(panel, legend, &size(660, height))
        }
        _ => {
            // The scene carries the panel title, which the renderer writes as the plot title.
            let scene = component_evolution_scene(panel, legend)?;
            let wide = options.plot_legend || options.slice_panels;
            let view = scene3d_svg(
                &scene,
                &camera(&panel.axis_labels),
                &size(if wide { 800 } else { 500 }, 440),
                &AxesOptions::default(),
            )?;
            if !options.slice_panels {
                return Ok(view);
            }
            let slices = slice_panels(result, panel, options, (component, iteration), work)?;
            let row = svg_grid(&slices, 3)?;
            svg_grid(&[view, row], 1)
        }
    }
}

/// Return the three slice panels of a separate three-coordinate figure.
fn slice_panels(
    result: &ComponentOptimizationResult,
    panel: &EvolutionPanel,
    options: &ComponentEvolutionOptions,
    (component, iteration): (usize, usize),
    work: &mut (usize, usize),
) -> Result<Vec<designopt_plotting::SvgPlot>> {
    let record = &result.iterations[iteration];
    let after = record.regions_after.as_ref().map(|r| &r[component]);
    let before = record.regions_before.as_ref().map(|r| &r[component]);
    let around = after.or(before);
    let center: Vec<f64> = match around {
        Some(region) => {
            let window = region.membership_box().unwrap_or(region.bounds());
            window
                .lower()
                .iter()
                .zip(window.upper())
                .map(|(l, u)| 0.5 * (l + u))
                .collect()
        }
        None => panel.limits.iter().map(|[l, u]| 0.5 * (l + u)).collect(),
    };
    let grid = CandidatePlotOptions {
        step_size: options.grid.step_size.or(Some(0.004)),
        ..options.grid.clone()
    };
    let mut plots = Vec::new();
    for p in 0..3 {
        let fixed = 2 - p;
        let shown: Vec<usize> = (0..3).filter(|&k| k != fixed).collect();
        let half = 0.05 * (panel.limits[fixed][1] - panel.limits[fixed][0]);
        let mut regions = Vec::new();
        for (region, state, style) in [
            (
                before,
                RegionState::Grown,
                RegionStyle {
                    fill_alpha: 0.2,
                    edge_width: 0.6,
                    ..options.grown_options.clone()
                },
            ),
            (
                after,
                RegionState::Trimmed,
                RegionStyle {
                    fill_alpha: 0.4,
                    edge_width: 1.2,
                    ..options.trimmed_options.clone()
                },
            ),
        ] {
            if let Some(region) = region {
                let mut values = center.clone();
                let envelope = region.plot_envelope();
                for &k in &shown {
                    values[k] = 0.5 * (envelope.lower()[k] + envelope.upper()[k]);
                }
                values[fixed] = values[fixed].clamp(
                    region.bounds().lower()[fixed],
                    region.bounds().upper()[fixed],
                );
                let slice = evolution_region_slice(region, &shown, Some(&values), &grid, work)?;
                regions.push(EvolutionRegion {
                    state,
                    slice,
                    style,
                });
            }
        }
        let near: Vec<usize> = (0..panel.sample_points.nrows())
            .filter(|&r| (panel.sample_points[[r, fixed]] - center[fixed]).abs() <= half)
            .collect();
        let points = Array2::from_shape_fn((near.len(), 2), |(r, k)| {
            panel.sample_points[[near[r], shown[k]]]
        });
        let shown_center = if center[fixed].abs() <= 1e-9 * (20.0 * half).max(1.0) {
            0.0
        } else {
            center[fixed]
        };
        let slice_panel = EvolutionPanel {
            title: format!(
                "slice at {} = {}\nsamples within ±{} of it",
                panel.axis_labels[fixed],
                coordinate_text(shown_center),
                coordinate_text(half)
            ),
            axis_labels: shown
                .iter()
                .map(|&k| panel.axis_labels[k].clone())
                .collect(),
            limits: shown.iter().map(|&k| panel.limits[k]).collect(),
            regions,
            sample_points: points,
            sample_classes: near.iter().map(|&r| panel.sample_classes[r]).collect(),
            sample_colors: near.iter().map(|&r| panel.sample_colors[r]).collect(),
            point_size: panel.point_size,
            phase: panel.phase,
            first_iteration: false,
        };
        let legend = EvolutionLegend::default();
        plots.push(component_evolution_svg(
            &slice_panel,
            &legend,
            &size(266, 300),
        )?);
    }
    Ok(plots)
}
