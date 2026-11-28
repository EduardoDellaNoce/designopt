// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Comparison views of several box and component SSO run histories.
//!
//! Behavior: [`sso_comparison_views`] draws the histories of several box and component runs in
//! shared views: `Measure`, `NormalizedMeasure`, `GrowthRate`, `NumberSamples` (not when every
//! run keeps one sample count), `TotalTime`, `MeasureRatioPurity`, `PurityNormalizedMeasure`,
//! `EvaluationsPurityNormalizedMeasure` (only when more than one per-iteration sample count
//! exists), and `ComparisonFinal`. Each run keeps one color, marker, and line pattern in every
//! view. A run whose last sample purity is below 1 gets an open end marker. With both methods
//! and more than four runs, the history views draw the box runs above the component runs on one
//! scale, each block with the range of the other method's runs as a grey band. A measure axis
//! is logarithmic when the last values span more than a factor of 100; otherwise an early peak
//! far above the settled values moves to a short upper panel (an axis break). When no run has an
//! iteration, the function returns no view.
//!
//! Theory: the settled level of a history is the 98th percentile of its values after the first
//! tenth (at least two values), where start peaks lie; a break is placed only when the largest
//! value exceeds 1.6 times that level, in the lowest clear gap (ratio at least 1.25) among the
//! distinct values at or above it. The percentile is the linear one of NumPy: sort the `N`
//! values, `h = (N - 1) q / 100`, and interpolate between the values at `floor(h)` and
//! `ceil(h)`. Each panel keeps one scale, so no value is read against the wrong axis.

use crate::frame::{GlyphPaint, text_width};
use crate::sso_frame::{
    Anchor, AxisSpec, FigureSpec, Fill, Key, Mark, Panel, PanelRow, Pos, Stroke, TickSpec,
    label_stack_height, landscape_frame, render, spread_labels,
};
use crate::sso_history::validate_history;
use crate::sso_metrics::{figure, finite_max, finite_min, finite_or_nan};
use crate::sso_text::{general, number, thousands, time_unit};
use crate::style::{
    CONTEXT_RUN_COLOR, FigureColumn, GUIDE_COLOR, MarkerShape, NEUTRAL_COLOR, OTHER_METHOD_BAND,
    OTHER_METHOD_EDGE, PHASE_COLOR, PHASE_EDGE_COLOR, RATIO_REFERENCE_COLOR, darker_color,
    is_light_color, item_color,
};
use crate::{FigureText, NamedPlot, Result, SsoPhase, SsoRunHistory, SsoRunKind, invalid};

/// One run of a comparison and its optional style.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SsoComparisonRun {
    /// The run history; its kind must match the family of the run list.
    pub history: SsoRunHistory,
    /// Run name; `None` gives `"box {i+1}"` or `"component {i+1}"` by position in the family.
    pub label: Option<String>,
    /// Run color; `None` gives the family color by position: the four item colors, then darker
    /// shades of them (factor 0.62), so both families start at the first item color.
    pub color: Option<[u8; 3]>,
    /// Run marker; `None` gives the family marker by position (box: square, diamond, filled
    /// plus, filled cross, pentagon, thin diamond; component: circle, triangle-up,
    /// triangle-down, hexagon, triangle-left, triangle-right; cycled).
    pub marker: Option<MarkerShape>,
    /// Dash pattern in multiples of the line width; `Some(vec![])` is solid. `None` gives the
    /// family pattern by position (box dashed patterns, component solid then dotted patterns).
    pub line_dash: Option<Vec<f64>>,
}

/// Options of [`sso_comparison_views`].
#[derive(Clone, Debug, PartialEq)]
pub struct SsoComparisonOptions {
    /// Width class of the figures. Default [`FigureColumn::Full`].
    pub column: FigureColumn,
    /// Largest number of records one view may draw; nothing is subsampled. Default 100 000.
    pub max_points: usize,
}

impl Default for SsoComparisonOptions {
    /// Full width and 100 000 records per view.
    fn default() -> Self {
        Self {
            column: FigureColumn::Full,
            max_points: 100_000,
        }
    }
}

/// Default markers of the box (first) and component (second) runs, one per run position.
const FAMILY_MARKERS: [[MarkerShape; 6]; 2] = [
    [
        MarkerShape::Square,
        MarkerShape::Diamond,
        MarkerShape::FilledPlus,
        MarkerShape::FilledCross,
        MarkerShape::Pentagon,
        MarkerShape::ThinDiamond,
    ],
    [
        MarkerShape::Circle,
        MarkerShape::TriangleUp,
        MarkerShape::TriangleDown,
        MarkerShape::Hexagon,
        MarkerShape::TriangleLeft,
        MarkerShape::TriangleRight,
    ],
];

/// Default dash patterns of the box runs, in multiples of the line width.
pub(crate) const BOX_DASHES: [&[f64]; 4] = [
    &[3.7, 1.6],
    &[8.0, 3.0],
    &[6.4, 1.6, 1.0, 1.6],
    &[8.0, 2.5, 1.5, 2.5],
];
/// Default dash patterns of the component runs, in multiples of the line width.
pub(crate) const COMPONENT_DASHES: [&[f64]; 6] = [
    &[],
    &[1.0, 1.65],
    &[5.0, 1.5, 1.0, 1.5, 1.0, 1.5],
    &[1.0, 3.0],
    &[5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    &[3.0, 1.0, 1.0, 1.0],
];
/// Caption of the degree sign after a run name.
pub(crate) const DEGREE_NOTE: &str = "° after a name: last sample purity below 1";
/// Iterations of the longest run above which only the last point keeps its marker.
const DENSE_POINTS: usize = 40;

/// One run with its resolved style.
#[derive(Clone)]
struct Series<'a> {
    history: &'a SsoRunHistory,
    /// Box runs are family 0, component runs family 1.
    family: usize,
    label: String,
    color: [u8; 3],
    marker: MarkerShape,
    /// Dash lengths in pixels; empty is solid.
    dash: Vec<f64>,
    width: f64,
    /// Name in captions and rows.
    run_name: String,
    /// Name at the end of a line in a panel shared by both methods.
    end_name: String,
}

impl Series<'_> {
    /// Return the purity with infinite values as NaN.
    fn purity(&self) -> Vec<f64> {
        finite_or_nan(&self.history.purity)
    }

    /// Return whether the last sample purity is below 1.
    fn open_end(&self) -> bool {
        self.history.purity.last().is_some_and(|p| *p < 1.0)
    }

    /// Return the line stroke of the run.
    fn stroke(&self) -> Stroke {
        Stroke::solid(self.color, self.width).dashed(&self.dash)
    }

    /// Return the marker paint of the run, open (white inside) or filled.
    fn paint(&self, open: bool) -> GlyphPaint {
        let edge = if is_light_color(self.color) {
            darker_color(self.color, 0.6)
        } else {
            self.color
        };
        GlyphPaint {
            fill: (!open).then_some(self.color),
            edge: Some((edge, 1.0)),
            opacity: 1.0,
        }
    }
}

/// Shared state of one comparison.
#[derive(Clone)]
struct Ctx<'a> {
    series: Vec<Series<'a>>,
    boxes: usize,
    dense: bool,
    x_range: [f64; 2],
    /// First consolidation iteration shared by every run.
    shared_start: Option<usize>,
    width: f64,
    /// Factor of every row height: the height scale of the width class, times the factor of the
    /// golden landscape frame when a view is built for it.
    height_scale: f64,
    /// Box and component members of the method blocks, when the runs are split.
    blocks: Option<Vec<Vec<usize>>>,
    headed: bool,
    single: bool,
}

/// Draw the comparison views of several box and component run histories.
///
/// Inputs: `box_runs` with box histories and `component_runs` with component histories, each
/// run with optional style fields (see [`SsoComparisonRun`]); `options`, the width class and the
/// record limit per view.
///
/// Output: the views of the module documentation in order, as [`NamedPlot`] values. A run without
/// iterations draws no curve and keeps its "unavailable" row in `ComparisonFinal`. When no run
/// has an iteration, the result is empty (after the validation below). Each plot counts its
/// finite drawn records in `plotted` and the omitted nonfinite records in `skipped`.
///
/// Errors (`InvalidInput`): `at least one box or component result is required`; `box_runs must
/// hold box histories and component_runs component histories`; `line_dash must hold nonnegative
/// finite lengths with a positive sum`; the label check of each label; the history validation of
/// [`crate::sso_metric_views`]; `max_points must be positive`; `view records exceed
/// max_points`; and `figure is too small for its text sizes: increase the width or reduce the text
/// sizes` for labels so wide that a data area would leave the figure.
///
/// Text: the views draw the default text sizes of [`crate::PlotOptions`], as
/// [`crate::sso_metric_views`] does, with the [`crate::TextInterpreter::Tex`] markup;
/// [`SsoComparisonOptions`] has no text-size fields.
pub fn sso_comparison_views(
    box_runs: &[SsoComparisonRun],
    component_runs: &[SsoComparisonRun],
    options: &SsoComparisonOptions,
) -> Result<Vec<NamedPlot>> {
    if box_runs.is_empty() && component_runs.is_empty() {
        return Err(invalid("at least one box or component result is required"));
    }
    if box_runs.iter().any(|r| r.history.kind != SsoRunKind::Box)
        || component_runs
            .iter()
            .any(|r| r.history.kind != SsoRunKind::Component)
    {
        return Err(invalid(
            "box_runs must hold box histories and component_runs component histories",
        ));
    }
    if options.max_points == 0 {
        return Err(invalid("max_points must be positive"));
    }
    for run in box_runs.iter().chain(component_runs) {
        if let Some(dash) = &run.line_dash
            && !dash.is_empty()
            && (dash.iter().any(|v| !v.is_finite() || *v < 0.0) || dash.iter().sum::<f64>() <= 0.0)
        {
            return Err(invalid(
                "line_dash must hold nonnegative finite lengths with a positive sum",
            ));
        }
        if let Some(label) = &run.label {
            crate::diagnostic::label_check(label)?;
        }
        validate_history(&run.history)?;
    }
    let longest = box_runs
        .iter()
        .chain(component_runs)
        .map(|r| r.history.iterations())
        .max()
        .unwrap_or(0);
    if longest == 0 {
        // No run has a retained iteration, so no view has evidence to draw.
        return Ok(Vec::new());
    }
    let ctx = Ctx::new(box_runs, component_runs, options.column, longest);
    let mut views = Vec::new();
    // `build` draws one view from the shared comparison values.
    let mut push = |name: &str, build: &dyn Fn(&Ctx<'_>) -> FigureSpec| -> Result<()> {
        let mut figure = build(&ctx);
        // A view with one or two rows of one panel each is a golden landscape figure: it is
        // built again with its row heights scaled to fill the frame. Views with more rows or
        // side-by-side panels keep their row heights.
        if let Some((height, factor)) = landscape_frame(&figure, options.column) {
            let fitted = Ctx {
                height_scale: ctx.height_scale * factor,
                ..ctx.clone()
            };
            figure = build(&fitted);
            figure.fixed_height = Some(height);
        }
        if figure.plotted + figure.skipped > options.max_points {
            return Err(invalid("view records exceed max_points"));
        }
        views.push(NamedPlot {
            name: name.into(),
            plot: render(&figure)?,
        });
        Ok(())
    };
    let (samples_note, constant_counts, varying) = ctx.samples_note();
    push("Measure", &|ctx| {
        ctx.history_view(&HistoryView {
            ylabel: "measure V".into(),
            values: Box::new(|s: &Series<'_>| finite_or_nan(&s.history.measure_before_trim)),
            allow_break: true,
            log_rule: true,
            notes: vec!["V: measure before trimming, in the units of the design space".into()],
            blocks: true,
            end_names: true,
            growth: false,
        })
    })?;
    push("NormalizedMeasure", &|ctx| {
        ctx.history_view(&HistoryView {
            ylabel: "normalized measure\nV_after / V_ds".into(),
            values: Box::new(normalized),
            allow_break: true,
            log_rule: true,
            notes: vec![NORMALIZED_NOTE.into()],
            blocks: true,
            end_names: true,
            growth: false,
        })
    })?;
    let growth_note = ctx
        .series
        .iter()
        .any(|s| s.history.growth_rate.iter().any(|v| !v.is_finite()))
        && ctx.shared_start.is_none();
    let growth_notes: Vec<String> = if growth_note {
        vec![
            "gaps: iterations without a recorded growth rate, such as consolidation iterations"
                .into(),
        ]
    } else {
        Vec::new()
    };
    push("GrowthRate", &|ctx| {
        ctx.history_view(&HistoryView {
            ylabel: "growth rate".into(),
            values: Box::new(|s: &Series<'_>| s.history.growth_rate.clone()),
            allow_break: false,
            log_rule: false,
            notes: growth_notes.clone(),
            blocks: true,
            end_names: false,
            growth: true,
        })
    })?;
    if !constant_counts {
        push("NumberSamples", &|ctx| {
            ctx.history_view(&HistoryView {
                ylabel: "samples per iteration".into(),
                values: Box::new(|s: &Series<'_>| {
                    s.history.evaluations.iter().map(|&e| e as f64).collect()
                }),
                allow_break: false,
                log_rule: false,
                notes: samples_note.clone().into_iter().collect(),
                blocks: false,
                end_names: false,
                growth: false,
            })
        })?;
    }
    let longest_time = finite_max(
        ctx.series
            .iter()
            .flat_map(|s| s.history.cumulative_time.iter().copied()),
    )
    .unwrap_or(0.0);
    let (factor, unit) = time_unit(longest_time);
    let mut time_notes =
        vec!["wall-clock time of the machine that ran the optimization".to_string()];
    if constant_counts {
        time_notes.extend(samples_note.clone());
    }
    push("TotalTime", &|ctx| {
        ctx.history_view(&HistoryView {
            ylabel: format!("cumulative time ({unit})"),
            values: Box::new(move |s: &Series<'_>| {
                finite_or_nan(&s.history.cumulative_time)
                    .iter()
                    .map(|v| v * factor)
                    .collect()
            }),
            allow_break: false,
            log_rule: false,
            notes: time_notes.clone(),
            blocks: false,
            end_names: true,
            growth: false,
        })
    })?;
    push("MeasureRatioPurity", &|ctx| ctx.ratio_view())?;
    push("PurityNormalizedMeasure", &|ctx| ctx.path_view())?;
    if varying {
        push("EvaluationsPurityNormalizedMeasure", &|ctx| {
            ctx.evaluations_view()
        })?;
    }
    push("ComparisonFinal", &|ctx| ctx.final_view())?;
    Ok(views)
}

/// Caption of the normalized measure.
const NORMALIZED_NOTE: &str = "V_after: measure after trimming; V_ds: design-space measure";

/// Return the normalized measure of a run, NaN where it is not recorded.
fn normalized(series: &Series<'_>) -> Vec<f64> {
    match &series.history.normalized_measure {
        Some(values) => finite_or_nan(values),
        None => vec![f64::NAN; series.history.iterations()],
    }
}

/// The values of one quantity for one run.
type ValueFn<'f> = Box<dyn Fn(&Series<'_>) -> Vec<f64> + 'f>;

/// Sample-count levels: the count and, per method, the run labels on that level.
type Levels<'a> = Vec<(usize, Vec<(&'a str, Vec<String>)>)>;

/// One history view: the quantity and its rules.
struct HistoryView<'f> {
    ylabel: String,
    values: ValueFn<'f>,
    allow_break: bool,
    log_rule: bool,
    notes: Vec<String>,
    blocks: bool,
    end_names: bool,
    growth: bool,
}

/// Return the linear percentile of NumPy (`numpy.percentile`, default method) of values.
pub(crate) fn percentile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let h = (sorted.len() - 1) as f64 * q / 100.0;
    let (low, high) = (h.floor() as usize, h.ceil() as usize);
    sorted[low] + (h - low as f64) * (sorted[high] - sorted[low])
}

/// Return the value just below the lowest clear gap (next value at least 1.25 times the one
/// before) among the distinct values at or above `base`, the value below the widest gap when no
/// clear gap exists, or `base` when fewer than two values lie at or above it.
pub(crate) fn widest_gap(values: &[f64], base: f64) -> f64 {
    let mut upper: Vec<f64> = values.iter().copied().filter(|v| *v >= base).collect();
    upper.sort_by(f64::total_cmp);
    upper.dedup();
    if upper.len() < 2 {
        return base;
    }
    let ratios: Vec<f64> = upper.windows(2).map(|w| w[1] / w[0]).collect();
    let index = ratios.iter().position(|r| *r >= 1.25).unwrap_or_else(|| {
        let mut best = 0;
        for (i, r) in ratios.iter().enumerate() {
            if *r > ratios[best] {
                best = i;
            }
        }
        best
    });
    upper[index]
}

/// Return the break value and the largest value of a linear history axis whose start peaks
/// would squeeze the settled values, or `None` when one axis shows all values well.
pub(crate) fn peak_break(curves: &[Vec<f64>], dense: bool) -> Option<(f64, f64)> {
    let later: Vec<f64> = curves
        .iter()
        .flat_map(|values| {
            let skip = 2usize.max(values.len().div_ceil(10));
            values.iter().skip(skip).copied().filter(|v| v.is_finite())
        })
        .collect();
    if later.is_empty() {
        return None;
    }
    let finite: Vec<f64> = curves
        .iter()
        .flatten()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let mut settled = percentile(&later, 98.0);
    let pooled_max = later.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if pooled_max <= 1.15 * settled {
        settled = pooled_max;
    }
    let largest = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if settled <= 0.0 || largest <= 1.6 * settled {
        return None;
    }
    if dense {
        let top = percentile(&later, 99.5);
        return (largest > 1.6 * top).then_some((1.1 * top, largest));
    }
    Some((widest_gap(&finite, settled), largest))
}

/// Return whether positive values span more than a factor of 100 (the logarithmic-scale rule).
pub(crate) fn is_wide(values: &[f64]) -> bool {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    !finite.is_empty()
        && finite.iter().all(|v| *v > 0.0)
        && finite.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            > 100.0 * finite.iter().copied().fold(f64::INFINITY, f64::min)
}

/// Return the limits `[low / pad, high * pad]` of a logarithmic axis over the values `low` to
/// `high`. The factor `pad` widens each side by the same distance on the axis, `log10(pad)`
/// decades.
///
/// Input: finite values `0 < low <= high` and a factor `pad >= 1`. Output: positive finite limits
/// that hold `[low, high]`. A widened limit without a positive finite `f64` value (the quotient
/// underflows to zero, or the product overflows to infinity) is replaced by the value limit of its
/// side. That side then has no margin, but every finite value keeps its place on the axis.
/// [`AxisSpec::log`] would replace a zero or infinite limit with a default range that hides the
/// values.
pub(crate) fn log_limits(low: f64, high: f64, pad: f64) -> [f64; 2] {
    let representable = |limit: f64| limit.is_finite() && limit > 0.0;
    let (below, above) = (low / pad, high * pad);
    [
        if representable(below) { below } else { low },
        if representable(above) { above } else { high },
    ]
}

/// The vertical rule of one history quantity: scale, break, and limits.
pub(crate) struct Scale {
    /// The main axis is logarithmic.
    pub(crate) log: bool,
    /// Break value and largest value of an axis break with an upper panel.
    pub(crate) strip: Option<(f64, f64)>,
    /// One value above the break, drawn as an edge arrow: run, iteration, value.
    pub(crate) single: Option<(usize, f64, f64)>,
    /// Limits of the main panel.
    pub(crate) main: [f64; 2],
    /// Limits and log flag of the upper panel.
    pub(crate) upper: Option<([f64; 2], bool)>,
    /// Caption of the break.
    pub(crate) note: Option<String>,
}

/// Return the vertical rule of a history quantity: log scale, axis break, and limits.
///
/// Inputs: the curves as horizontal and vertical values; `allow_break`, whether the axis may
/// break; `log_rule`, whether the logarithmic rule applies; `fixed_break`, a value that switches the
/// break on instead of [`peak_break`]; `dense`, whether the curves mark only their last point.
/// Output: the [`Scale`]. The logarithmic rule tests the last finite value of each curve with
/// [`is_wide`]. A logarithmic main or upper panel widens its value range by the factor 1.3 on
/// each side with [`log_limits`]. The SSO comparison and batch views share this one rule.
pub(crate) fn history_scale(
    curves: &[(Vec<f64>, Vec<f64>)],
    allow_break: bool,
    log_rule: bool,
    fixed_break: Option<f64>,
    dense: bool,
) -> Scale {
    let ys: Vec<Vec<f64>> = curves.iter().map(|c| c.1.clone()).collect();
    let finite: Vec<f64> = ys
        .iter()
        .flatten()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let lasts: Vec<f64> = ys
        .iter()
        .filter_map(|values| values.iter().rev().find(|v| v.is_finite()).copied())
        .collect();
    let log = fixed_break.is_none() && allow_break && log_rule && is_wide(&lasts);
    let mut peaks = if !allow_break {
        None
    } else if let Some(fixed) = fixed_break {
        let largest = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (largest > fixed).then(|| (widest_gap(&finite, 0.75 * fixed), largest))
    } else if !log {
        peak_break(&ys, dense)
    } else {
        None
    };
    let mut single = None;
    if let Some((threshold, _)) = peaks {
        let above: Vec<(usize, f64, f64)> = curves
            .iter()
            .enumerate()
            .flat_map(|(i, (x, y))| {
                x.iter()
                    .zip(y)
                    .filter(|(_, v)| v.is_finite() && **v > threshold)
                    .map(move |(a, b)| (i, *a, *b))
            })
            .collect();
        if above.len() == 1 {
            single = Some(above[0]);
        }
    }
    // A logarithmic axis has no place for zero, so its lower limit comes from the smallest
    // positive value: a history that starts at zero keeps its positive values on the axis.
    let low_all = if log {
        finite_min(finite.iter().copied().filter(|v| *v > 0.0))
    } else {
        finite_min(finite.iter().copied())
    }
    .unwrap_or(0.0);
    let high_all = finite_max(finite.iter().copied()).unwrap_or(1.0);
    // Lower limit of a linear main axis; a logarithmic one takes its limits from `log_limits`.
    let bottom = if low_all >= 0.0 {
        0.0
    } else {
        low_all - 0.05 * (high_all - low_all).abs().max(1e-12)
    };
    let mut note = None;
    let mut upper = None;
    let main = if log {
        log_limits(low_all, high_all, 1.3)
    } else if let (Some((threshold, _)), Some(_)) = (peaks, single) {
        note =
            Some("arrow at the top edge: one value above the axis, written above the arrow".into());
        [bottom, threshold + 0.08 * (threshold - bottom)]
    } else if let Some((threshold, largest)) = peaks {
        let lower: Vec<f64> = finite.iter().copied().filter(|v| *v <= threshold).collect();
        let upper_values: Vec<f64> = finite.iter().copied().filter(|v| *v > threshold).collect();
        let below_top = finite_max(lower.iter().copied()).unwrap_or(threshold);
        let smallest = finite_min(upper_values.iter().copied()).unwrap_or(threshold);
        upper = Some(if largest > 10.0 * smallest {
            let [below, above] = log_limits(smallest, largest, 1.3);
            (
                [below.max(threshold + 0.5 * (smallest - threshold)), above],
                true,
            )
        } else {
            let spread = if largest > smallest {
                largest - smallest
            } else {
                0.2 * smallest
            };
            (
                [
                    (smallest - 0.15 * spread).max(threshold + 0.5 * (smallest - threshold)),
                    largest + 0.1 * spread,
                ],
                false,
            )
        });
        note = Some(format!(
            "axis break: values above {} in the upper panel (largest {})",
            number(threshold),
            number(largest)
        ));
        [bottom, below_top + 0.05 * (below_top - bottom)]
    } else {
        let top = high_all + 0.05 * (high_all - bottom).abs().max(1e-12);
        [bottom, if top > bottom { top } else { bottom + 1.0 }]
    };
    if single.is_some() {
        peaks = peaks.map(|(t, _)| (t, t));
    }
    Scale {
        log,
        strip: if single.is_some() { None } else { peaks },
        single,
        main,
        upper,
        note,
    }
}

impl<'a> Ctx<'a> {
    /// Resolve the run styles and the shared rules.
    fn new(
        box_runs: &'a [SsoComparisonRun],
        component_runs: &'a [SsoComparisonRun],
        column: FigureColumn,
        longest: usize,
    ) -> Self {
        let dense = longest > DENSE_POINTS;
        let width = if dense { 1.5 } else { 1.6 };
        let headed = box_runs
            .iter()
            .chain(component_runs)
            .any(|r| r.label.is_some())
            && !box_runs.is_empty()
            && !component_runs.is_empty();
        let single = column == FigureColumn::Single;
        let mut series = Vec::new();
        for (family, runs) in [box_runs, component_runs].into_iter().enumerate() {
            let method = if family == 0 { "box" } else { "component" };
            for (i, run) in runs.iter().enumerate() {
                let label = run
                    .label
                    .clone()
                    .unwrap_or_else(|| format!("{method} {}", i + 1));
                let color = run.color.unwrap_or_else(|| {
                    let color = item_color(i);
                    if i % 8 < 4 {
                        color
                    } else {
                        darker_color(color, 0.62)
                    }
                });
                let marker = run
                    .marker
                    .unwrap_or(FAMILY_MARKERS[family][i % FAMILY_MARKERS[family].len()]);
                let pattern: Vec<f64> = match &run.line_dash {
                    Some(dash) => dash.clone(),
                    None if family == 0 => BOX_DASHES[i % BOX_DASHES.len()].to_vec(),
                    None => COMPONENT_DASHES[i % COMPONENT_DASHES.len()].to_vec(),
                };
                // Dotted patterns (every dash at most one line width) get a thicker line.
                let dotted = !pattern.is_empty() && pattern.iter().step_by(2).all(|d| *d <= 1.0);
                let line_width = if dotted { 1.35 * width } else { width };
                let short = if single { "comp." } else { "component" };
                let run_name = if headed {
                    format!("{label} ({})", if family == 0 { "box" } else { short })
                } else {
                    label.clone()
                };
                let end_name = if label.starts_with(method) {
                    label.clone()
                } else {
                    format!("{label} ({})", if family == 0 { "box" } else { "comp." })
                };
                series.push(Series {
                    history: &run.history,
                    family,
                    label,
                    color,
                    marker,
                    dash: pattern.iter().map(|d| d * line_width).collect(),
                    width: line_width,
                    run_name,
                    end_name,
                });
            }
        }
        let pad = (0.012 * longest as f64).max(0.5);
        let starts: Vec<Option<usize>> = series
            .iter()
            .map(|s| {
                s.history
                    .phase
                    .iter()
                    .position(|p| *p == SsoPhase::Consolidation)
                    .map(|i| i + 1)
            })
            .collect();
        let shared_start = if starts.iter().all(|s| *s == starts[0]) {
            starts[0]
        } else {
            None
        };
        let boxes = box_runs.len();
        let split = boxes > 0 && !component_runs.is_empty() && series.len() > 4;
        Self {
            blocks: split.then(|| vec![(0..boxes).collect(), (boxes..series.len()).collect()]),
            series,
            boxes,
            dense,
            x_range: [1.0 - pad, longest as f64 + pad],
            shared_start,
            width: f64::from(column.width()),
            height_scale: column.height_scale(),
            headed,
            single,
        }
    }

    /// Return the samples note, whether every run keeps one count, and whether more than one
    /// distinct count exists over all runs and iterations.
    fn samples_note(&self) -> (Option<String>, bool, bool) {
        let mut all: Vec<usize> = self
            .series
            .iter()
            .flat_map(|s| s.history.evaluations.iter().copied())
            .collect();
        all.sort_unstable();
        all.dedup();
        let mut levels: Levels<'_> = Vec::new();
        let mut constant = 0;
        for s in &self.series {
            let counts = &s.history.evaluations;
            if counts.is_empty() || counts.iter().any(|&c| c != counts[0]) {
                continue;
            }
            constant += 1;
            let method = if s.family == 0 { "box" } else { "comp." };
            let label = s
                .label
                .strip_prefix("box ")
                .or_else(|| s.label.strip_prefix("component "))
                .unwrap_or(&s.label)
                .to_string();
            let level = match levels.iter_mut().find(|(value, _)| *value == counts[0]) {
                Some(level) => level,
                None => {
                    levels.push((counts[0], Vec::new()));
                    levels.last_mut().expect("a level exists")
                }
            };
            match level.1.iter_mut().find(|(m, _)| *m == method) {
                Some((_, labels)) => labels.push(label),
                None => level.1.push((method, vec![label])),
            }
        }
        let constant_counts = constant == self.series.len();
        let note = if all.len() == 1 {
            Some(format!(
                "all runs: {} samples in every iteration",
                general(all[0] as f64)
            ))
        } else if constant_counts {
            levels.sort_by_key(|(value, _)| *value);
            let parts: Vec<String> = levels
                .iter()
                .map(|(value, methods)| {
                    let names: Vec<String> = methods
                        .iter()
                        .map(|(method, labels)| format!("{method} {}", labels.join(", ")))
                        .collect();
                    format!("{}: {}", general(*value as f64), names.join(", "))
                })
                .collect();
            Some(format!("samples per iteration: {}", parts.join("; ")))
        } else {
            None
        };
        (note, constant_counts, all.len() > 1)
    }

    /// Return the width of the wide views (`PurityNormalizedMeasure`, `ComparisonFinal`): 720
    /// pixels at full width, the single-column width otherwise.
    fn wide_width(&self) -> f64 {
        if self.single { self.width } else { 720.0 }
    }

    /// Return the members of each block of a view.
    fn view_blocks(&self, blocks: bool) -> Vec<Vec<usize>> {
        match (&self.blocks, blocks) {
            (Some(groups), true) => groups.clone(),
            _ => vec![(0..self.series.len()).collect()],
        }
    }

    /// Return the iteration axis.
    fn iteration_axis(&self, labeled: bool) -> AxisSpec {
        let axis = AxisSpec::linear(
            self.x_range[0],
            self.x_range[1],
            if labeled { "iteration k" } else { "" },
        )
        .with_ticks(TickSpec::Integer);
        if labeled { axis } else { axis.unlabeled() }
    }

    /// Return the shading marks of the shared consolidation phase.
    fn shading(&self) -> Vec<Mark> {
        match self.shared_start {
            Some(start) => vec![
                Mark::Span {
                    x: [start as f64 - 0.5, self.x_range[1]],
                    y: [0.0, 1.0],
                    fill: Fill::plain(PHASE_COLOR, 0.25),
                },
                Mark::VLine {
                    x: start as f64 - 0.5,
                    stroke: Stroke::solid(PHASE_EDGE_COLOR, 0.8),
                },
            ],
            None => Vec::new(),
        }
    }

    /// Return the legend: headers when the runs are headed, one key per run.
    fn legend(&self, line_only: bool) -> Vec<Key> {
        let mut keys = Vec::new();
        for family in 0..2 {
            let members: Vec<&Series<'_>> =
                self.series.iter().filter(|s| s.family == family).collect();
            if members.is_empty() {
                continue;
            }
            if !keys.is_empty() {
                keys.push(Key::Break);
            }
            if self.headed {
                keys.push(Key::Header {
                    text: if family == 0 {
                        "box runs:".into()
                    } else {
                        "component runs:".into()
                    },
                });
            }
            for s in members {
                keys.push(Key::Line {
                    text: s.label.clone(),
                    stroke: s.stroke(),
                    glyph: (!line_only).then_some((s.marker, s.paint(false))),
                });
            }
        }
        keys
    }

    /// Return the line and marker marks of one curve between `low` and `high`, and whether an
    /// open end marker was drawn. Dense histories mark only their last finite point.
    fn curve(
        &self,
        position: usize,
        x: &[f64],
        y: &[f64],
        range: [f64; 2],
        markers: bool,
        open_end: bool,
    ) -> (Vec<Mark>, bool) {
        let s = &self.series[position];
        let points: Vec<[f64; 2]> = x.iter().zip(y).map(|(a, b)| [*a, *b]).collect();
        let mut marks = vec![Mark::Line {
            points: points.clone(),
            stroke: s.stroke(),
        }];
        let finite: Vec<usize> = (0..points.len()).filter(|&i| y[i].is_finite()).collect();
        let marked: Vec<usize> = if self.dense {
            finite.last().copied().into_iter().collect()
        } else {
            finite.clone()
        };
        let inside = |i: &usize| y[*i] >= range[0] && y[*i] <= range[1];
        let radius = 3.0;
        if markers {
            let chosen: Vec<[f64; 2]> = marked
                .iter()
                .filter(|i| inside(i))
                .map(|&i| points[i])
                .collect();
            marks.push(Mark::Glyphs {
                points: chosen,
                shape: s.marker,
                radius,
                paint: s.paint(false),
            });
        }
        let mut opened = false;
        if open_end
            && s.open_end()
            && let Some(&last) = finite.last()
            && last + 1 == points.len()
            && inside(&last)
        {
            marks.push(Mark::Glyphs {
                points: vec![points[last]],
                shape: s.marker,
                radius,
                paint: s.paint(true),
            });
            opened = true;
        }
        (marks, opened)
    }

    /// Return the grey band of the minimum-to-maximum range of other curves.
    ///
    /// Each curve counts only where its drawn line exists: on a segment between two neighboring
    /// recorded points at different positions that both have a finite value, interpolated
    /// linearly. The grid holds every recorded position of the curves. An interval between two
    /// neighboring grid positions that no segment covers breaks the band, so the fill and its
    /// edges leave the gap open, as the lines do. A curve without a drawn segment, such as
    /// `[1, NaN, 2]`, adds nothing; without any drawn segment, no band is drawn.
    fn range_band(&self, curves: &[(Vec<f64>, Vec<f64>)], others: &[usize]) -> Vec<Mark> {
        // Recorded points with a finite position, sorted by position; a value may be NaN. A curve
        // with fewer than two finite values draws no segment and adds no grid position.
        let lines: Vec<Vec<[f64; 2]>> = others
            .iter()
            .map(|&i| {
                let mut line: Vec<[f64; 2]> = curves[i]
                    .0
                    .iter()
                    .zip(&curves[i].1)
                    .filter(|(x, _)| x.is_finite())
                    .map(|(x, y)| [*x, *y])
                    .collect();
                line.sort_by(|a, b| a[0].total_cmp(&b[0]));
                line
            })
            .filter(|line| line.iter().filter(|p| p[1].is_finite()).count() >= 2)
            .collect();
        let mut grid: Vec<f64> = lines.iter().flatten().map(|p| p[0]).collect();
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        // Lowest and highest drawn value at each grid position, and whether a drawn segment
        // covers each interval between neighboring grid positions.
        let mut low = vec![f64::INFINITY; grid.len()];
        let mut high = vec![f64::NEG_INFINITY; grid.len()];
        let mut covered = vec![false; grid.len().saturating_sub(1)];
        for line in &lines {
            // Segments of one line run left to right, so the grid search only moves forward.
            let mut start = 0;
            for pair in line.windows(2) {
                let ([x0, y0], [x1, y1]) = (pair[0], pair[1]);
                if !(x1 > x0 && y0.is_finite() && y1.is_finite()) {
                    continue;
                }
                while grid[start] < x0 {
                    start += 1;
                }
                let mut j = start;
                while j < grid.len() && grid[j] <= x1 {
                    let y = y0 + (grid[j] - x0) / (x1 - x0) * (y1 - y0);
                    low[j] = low[j].min(y);
                    high[j] = high[j].max(y);
                    if grid[j] < x1 {
                        covered[j] = true;
                    }
                    j += 1;
                }
            }
        }
        // Each run of grid positions joined by covered intervals is one piece of the band.
        let mut marks = Vec::new();
        let mut piece: Vec<usize> = Vec::new();
        for j in 0..=grid.len() {
            if j < grid.len() && (piece.is_empty() || covered[j - 1]) {
                piece.push(j);
                continue;
            }
            if piece.len() >= 2 {
                let lower: Vec<[f64; 2]> = piece.iter().map(|&k| [grid[k], low[k]]).collect();
                let upper: Vec<[f64; 2]> = piece.iter().map(|&k| [grid[k], high[k]]).collect();
                let mut polygon = lower.clone();
                polygon.extend(upper.iter().rev());
                marks.push(Mark::Polygon {
                    points: polygon,
                    fill: Fill::plain(OTHER_METHOD_BAND, 0.35),
                });
                for edge in [lower, upper] {
                    marks.push(Mark::Line {
                        points: edge,
                        stroke: Stroke::solid(OTHER_METHOD_EDGE, 0.6),
                    });
                }
            }
            piece = if j < grid.len() { vec![j] } else { Vec::new() };
        }
        marks
    }

    /// Return the vertical rule of a quantity: log scale, axis break, and limits
    /// ([`history_scale`] with the density of this comparison).
    fn scale(
        &self,
        curves: &[(Vec<f64>, Vec<f64>)],
        allow_break: bool,
        log_rule: bool,
        fixed_break: Option<f64>,
    ) -> Scale {
        history_scale(curves, allow_break, log_rule, fixed_break, self.dense)
    }

    /// Return the end-name marks of the curves of a panel, the right room they need, and the data
    /// height their stack needs.
    ///
    /// Inputs: the drawn runs, their curves, the vertical axis of the panel, its drawn data height
    /// in pixels, and whether a name gives the method. The names of the curves that end inside the
    /// axis limits stand 14 pixels apart and stay inside the panel ([`spread_labels`]) when the
    /// panel is at least the stack height ([`label_stack_height`]); the caller sets that height as
    /// the [`Panel::min_height`] of the panel.
    fn end_names(
        &self,
        members: &[usize],
        curves: &[(Vec<f64>, Vec<f64>)],
        axis: &AxisSpec,
        height: f64,
        shared: bool,
    ) -> (Vec<Mark>, f64, f64) {
        let mut ends: Vec<(f64, usize)> = members
            .iter()
            .filter_map(|&i| {
                let y = curves[i].1.last().copied()?;
                (y.is_finite() && y >= axis.low && y <= axis.high).then_some((y, i))
            })
            .collect();
        ends.sort_by(|a, b| a.0.total_cmp(&b.0));
        // The baseline lies `dy` below the anchor: one font size of text above the baseline and
        // a quarter font size below it.
        let (size, dy) = (FigureText::STANDARD.text, 4.0);
        let values: Vec<f64> = ends.iter().map(|(y, _)| *y).collect();
        let extent = [size - dy, dy + 0.25 * size];
        let placed = spread_labels(&values, axis, height, 14.0, extent);
        let mut marks = Vec::new();
        let mut room: f64 = 0.0;
        for ((_, i), &position) in ends.iter().zip(&placed) {
            let s = &self.series[*i];
            let mut name = if shared {
                s.end_name.clone()
            } else {
                s.label.clone()
            };
            if s.open_end() {
                name.push('°');
            }
            room = room.max(text_width(&crate::escape(&name), size) + 10.0);
            let color = if is_light_color(s.color) {
                darker_color(s.color, 0.6)
            } else {
                s.color
            };
            marks.push(Mark::Text {
                x: Pos::Frac(1.0),
                y: Pos::Data(position),
                dx: 5.0,
                dy,
                text: name,
                anchor: Anchor::Start,
                color,
                size,
                clip: false,
            });
        }
        (marks, room, label_stack_height(placed.len(), 14.0, extent))
    }

    /// Return the open-marker and degree captions of a view.
    fn status_notes(opened: bool, named: bool) -> Option<String> {
        match (opened, named) {
            (true, true) => {
                Some("open end marker or ° after a name: last sample purity below 1".into())
            }
            (true, false) => Some("open end marker: last sample purity below 1".into()),
            (false, true) => Some(DEGREE_NOTE.into()),
            (false, false) => None,
        }
    }

    /// Return the panels of one history quantity for each block: optional upper panel, main
    /// panel, and the block members, with the captions of the break and the band.
    #[allow(
        clippy::type_complexity,
        clippy::too_many_arguments,
        reason = "Blocks of panels with their members are one result of the layout, and each argument is one rule of the quantity."
    )]
    fn history_blocks(
        &self,
        curves: &[(Vec<f64>, Vec<f64>)],
        x_axis: &dyn Fn(bool) -> AxisSpec,
        ylabel: &str,
        rule: (bool, bool, Option<f64>),
        blocks: bool,
        two_panel: bool,
        last_labels_x: bool,
    ) -> (Vec<(Option<Panel>, Panel, Vec<usize>)>, Vec<String>, bool) {
        let scale = self.scale(curves, rule.0, rule.1, rule.2);
        let groups = self.view_blocks(blocks);
        let mut notes = Vec::new();
        let mut opened = false;
        let mut banded = false;
        let mut result = Vec::new();
        let count = groups.len();
        for (index, members) in groups.iter().enumerate() {
            let labeled = last_labels_x && index + 1 == count;
            let y = if scale.log {
                AxisSpec::log(scale.main[0], scale.main[1], ylabel)
            } else {
                AxisSpec::linear(scale.main[0], scale.main[1], ylabel)
            };
            let mut main = Panel::new(x_axis(labeled), y);
            if self.blocks.is_some() && blocks {
                let others: Vec<usize> = (0..self.series.len())
                    .filter(|i| !members.contains(i))
                    .collect();
                let band = self.range_band(curves, &others);
                banded |= !band.is_empty();
                main.marks.extend(band);
            }
            let mut strip = scale.upper.map(|(limits, log)| {
                let y = if log {
                    AxisSpec::log(limits[0], limits[1], "")
                } else {
                    AxisSpec::linear(limits[0], limits[1], "")
                };
                let mut panel = Panel::new(x_axis(false), y);
                panel.break_bottom = true;
                panel
            });
            if strip.is_some() {
                main.break_top = true;
            }
            for &i in members {
                let (x, y) = &curves[i];
                let threshold = scale.strip.map_or(f64::INFINITY, |s| s.0);
                let (marks, open) = self.curve(
                    i,
                    x,
                    y,
                    [f64::NEG_INFINITY, threshold.min(f64::INFINITY)],
                    true,
                    true,
                );
                opened |= open;
                main.marks.extend(marks);
                if let Some(panel) = strip.as_mut() {
                    let (marks, open) = self.curve(i, x, y, [threshold, f64::INFINITY], true, true);
                    opened |= open;
                    panel.marks.extend(marks);
                }
            }
            if let Some((position, x, value)) = scale.single
                && members.contains(&position)
            {
                let s = &self.series[position];
                main.marks.push(Mark::Arrow { x, color: s.color });
                main.marks.push(Mark::Text {
                    x: Pos::Data(x),
                    y: Pos::Frac(1.0),
                    dx: 0.0,
                    dy: -4.0,
                    text: format!("{} ({})", number(value), s.label),
                    anchor: Anchor::Middle,
                    color: [0x22; 3],
                    size: FigureText::STANDARD.text,
                    clip: false,
                });
            }
            result.push((strip, main, members.clone()));
        }
        if banded {
            notes.push(format!(
                "grey band{}: minimum-to-maximum range of the other method's runs",
                if two_panel {
                    " (in the measure panels)"
                } else {
                    ""
                }
            ));
        }
        if let Some(note) = scale.note {
            notes.push(if count > 1 {
                note.replace("the upper panel", "the upper panel of each method")
            } else {
                note
            });
        }
        (result, notes, opened)
    }

    /// Return a figure of block rows from the panels of each block.
    fn block_rows(&self, figure: &mut FigureSpec, blocks: Vec<Vec<Panel>>, heights: &[f64]) {
        let count = blocks.len();
        for (index, panels) in blocks.into_iter().enumerate() {
            for (row, panel) in panels.into_iter().enumerate() {
                let heading = if count > 1 && row == 0 {
                    if index == 0 {
                        "box runs"
                    } else {
                        "component runs"
                    }
                    .to_string()
                } else {
                    String::new()
                };
                figure.rows.push(PanelRow {
                    height: heights[row.min(heights.len() - 1)] * self.height_scale,
                    panels: vec![panel],
                    weights: Vec::new(),
                    gap: if row == 0 && index > 0 { 10.0 } else { 0.0 },
                    heading,
                });
            }
        }
    }

    /// Return a history view over the iterations: one line per run.
    fn history_view(&self, view: &HistoryView<'_>) -> FigureSpec {
        let mut figure = figure(self.width);
        let curves: Vec<(Vec<f64>, Vec<f64>)> = self
            .series
            .iter()
            .map(|s| {
                let y = (view.values)(s);
                ((1..=y.len()).map(|k| k as f64).collect(), y)
            })
            .collect();
        for (_, y) in &curves {
            count_into(&mut figure, y);
        }
        let x_axis = |labeled: bool| self.iteration_axis(labeled);
        let (blocks, block_notes, mut opened) = self.history_blocks(
            &curves,
            &x_axis,
            &view.ylabel,
            (view.allow_break, view.log_rule, None),
            view.blocks,
            false,
            true,
        );
        let line_only = view.growth && self.dense;
        let shared = blocks.len() == 1;
        let mut named = false;
        let mut panel_blocks = Vec::new();
        let main_height = if blocks.len() > 1 { 200.0 } else { 300.0 };
        let mut heights = Vec::new();
        for (strip, mut main, members) in blocks {
            let mut shading = self.shading();
            if view.growth
                && let Some(start) = self.shared_start
            {
                shading.push(Mark::Text {
                    x: Pos::Data(0.5 * (start as f64 - 0.5 + self.x_range[1])),
                    y: Pos::Frac(0.5),
                    dx: 0.0,
                    dy: 0.0,
                    text: "growth rate\nnot recorded".into(),
                    anchor: Anchor::Middle,
                    color: NEUTRAL_COLOR,
                    size: FigureText::STANDARD.text,
                    clip: true,
                });
            }
            if line_only {
                main.marks.retain(|m| !matches!(m, Mark::Glyphs { .. }));
            }
            shading.append(&mut main.marks);
            main.marks = shading;
            if view.end_names && members.len() <= 8 {
                let drawn = main_height * self.height_scale;
                let (marks, room, needed) =
                    self.end_names(&members, &curves, &main.y, drawn, shared);
                named |= self.series.iter().any(|s| s.open_end());
                main.marks.extend(marks);
                main.right_room = room;
                main.min_height = needed;
            }
            if view.growth && self.shared_start.is_some() {
                main.y = AxisSpec::linear(0.0, growth_top(&curves), &view.ylabel)
                    .with_ticks(main.y.ticks.clone());
                main.y.tick_labels = true;
            }
            let mut panels = Vec::new();
            heights.clear();
            if let Some(mut strip) = strip {
                strip.marks.splice(0..0, self.shading());
                panels.push(strip);
                heights.push(main_height * 0.25);
            }
            panels.push(main);
            heights.push(main_height);
            panel_blocks.push(panels);
        }
        if view.growth {
            opened = opened && !line_only;
        }
        self.block_rows(&mut figure, panel_blocks, &heights);
        figure.legend = self.legend(line_only);
        figure.notes = view.notes.clone();
        figure.notes.extend(block_notes);
        if self.shared_start.is_some() {
            figure.notes.push("shaded: consolidation phase".into());
        }
        let labeled_open = view.end_names && self.series.iter().any(|s| s.open_end());
        figure
            .notes
            .extend(Self::status_notes(opened, labeled_open && named));
        figure
    }

    /// View 6, `MeasureRatioPurity`: the measure ratio of consecutive iterations above the
    /// sample purity, with a fixed break when a ratio exceeds 2.
    fn ratio_view(&self) -> FigureSpec {
        let mut figure = figure(self.width);
        let curves: Vec<(Vec<f64>, Vec<f64>)> = self
            .series
            .iter()
            .map(|s| {
                let before = finite_or_nan(&s.history.measure_before_trim);
                let ratio: Vec<f64> = before
                    .windows(2)
                    .map(|w| if w[0] != 0.0 { w[1] / w[0] } else { f64::NAN })
                    .collect();
                ((2..=before.len()).map(|k| k as f64).collect(), ratio)
            })
            .collect();
        for (_, y) in &curves {
            count_into(&mut figure, y);
        }
        let x_axis = |labeled: bool| self.iteration_axis(labeled);
        let (blocks, block_notes, mut opened) = self.history_blocks(
            &curves,
            &x_axis,
            "measure ratio\nV_k / V_(k-1)",
            (true, false, Some(2.0)),
            true,
            true,
            false,
        );
        let mut notes = vec!["V_k: measure before trimming in iteration k".to_string()];
        notes.extend(block_notes);
        let count = blocks.len();
        let shared = count == 1;
        let mut panel_blocks = Vec::new();
        let mut heights = Vec::new();
        let fraction = TickSpec::Fixed(vec![
            (0.0, "0".into()),
            (0.5, "0.5".into()),
            (1.0, "1".into()),
        ]);
        for (index, (strip, mut main, members)) in blocks.into_iter().enumerate() {
            let mut marks = self.shading();
            marks.push(Mark::HLine {
                y: 1.0,
                x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                stroke: Stroke::solid(RATIO_REFERENCE_COLOR, 0.8),
            });
            marks.push(Mark::Text {
                x: Pos::Frac(0.0),
                y: Pos::Data(1.0),
                dx: 4.0,
                dy: -4.0,
                text: "V_k = V_(k-1)".into(),
                anchor: Anchor::Start,
                color: RATIO_REFERENCE_COLOR,
                size: FigureText::STANDARD.text,
                clip: true,
            });
            marks.append(&mut main.marks);
            main.marks = marks;
            let mut purity = Panel::new(
                self.iteration_axis(index + 1 == count),
                AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(fraction.clone()),
            );
            purity.marks = self.shading();
            let mut purity_curves = Vec::new();
            for &i in &members {
                let y = self.series[i].purity();
                let x: Vec<f64> = (1..=y.len()).map(|k| k as f64).collect();
                let (marks, open) =
                    self.curve(i, &x, &y, [f64::NEG_INFINITY, f64::INFINITY], true, true);
                opened |= open;
                purity.marks.extend(marks);
                count_into(&mut figure, &y);
                purity_curves.push((x, y));
            }
            if members.len() <= 8 {
                let all: Vec<(Vec<f64>, Vec<f64>)> = self
                    .series
                    .iter()
                    .map(|s| {
                        let y = s.purity();
                        ((1..=y.len()).map(|k| k as f64).collect(), y)
                    })
                    .collect();
                let drawn = 120.0 * self.height_scale;
                let (marks, room, needed) =
                    self.end_names(&members, &all, &purity.y, drawn, shared);
                purity.marks.extend(marks);
                purity.right_room = room;
                purity.min_height = needed;
                main.right_room = room;
            }
            heights.clear();
            let mut panels = Vec::new();
            if let Some(mut strip) = strip {
                strip.marks.splice(0..0, self.shading());
                panels.push(strip);
                heights.push(50.0);
            }
            panels.push(main);
            heights.push(180.0);
            panels.push(purity);
            heights.push(120.0);
            panel_blocks.push(panels);
        }
        self.block_rows(&mut figure, panel_blocks, &heights);
        figure.legend = self.legend(false);
        if self.shared_start.is_some() {
            notes.push("shaded: consolidation phase".into());
        }
        let named = self.series.len() <= 8 && self.series.iter().any(|s| s.open_end());
        notes.extend(Self::status_notes(opened, named));
        figure.notes = notes;
        figure
    }

    /// View 7, `PurityNormalizedMeasure`: the consolidation path of each run in the plane of
    /// purity and normalized measure, with detail panels near purity 1.
    fn path_view(&self) -> FigureSpec {
        let mut figure = figure(self.wide_width());
        let detail_low = 0.9;
        let paths: Vec<Option<(Vec<f64>, Vec<f64>)>> = self
            .series
            .iter()
            .map(|s| {
                let n = s.history.iterations();
                if n == 0 {
                    return None;
                }
                let start = s
                    .history
                    .phase
                    .iter()
                    .position(|p| *p == SsoPhase::Consolidation)
                    .map(|i| i + 1);
                let first = match start {
                    Some(start) if start >= 2 => start - 2,
                    _ => n - 1,
                };
                Some((
                    s.purity()[first..].to_vec(),
                    normalized(s)[first..].to_vec(),
                ))
            })
            .collect();
        let window: Vec<f64> = paths
            .iter()
            .flatten()
            .flat_map(|(x, y)| {
                x.iter()
                    .zip(y)
                    .filter(|(p, v)| **p >= detail_low && v.is_finite())
                    .map(|(_, v)| *v)
            })
            .collect();
        let drawn = |x: &[f64], y: &[f64], i: usize| x[i].is_finite() && y[i].is_finite();
        let any_path = paths
            .iter()
            .flatten()
            .any(|(x, y)| (1..x.len()).any(|i| drawn(x, y, i - 1) && drawn(x, y, i)));
        let any_end = paths
            .iter()
            .flatten()
            .any(|(x, y)| drawn(x, y, x.len() - 1));
        let lasts: Vec<f64> = paths
            .iter()
            .flatten()
            .filter_map(|(_, y)| y.iter().rev().find(|v| v.is_finite()).copied())
            .collect();
        let all_y: Vec<f64> = paths
            .iter()
            .flatten()
            .flat_map(|(_, y)| y.iter().copied())
            .collect();
        let log = is_wide(&lasts);
        // A logarithmic axis starts below the smallest positive value, as in the history views.
        let low = if log {
            finite_min(all_y.iter().copied().filter(|v| *v > 0.0))
        } else {
            finite_min(all_y.iter().copied())
        }
        .unwrap_or(0.0);
        let high = finite_max(all_y.iter().copied()).unwrap_or(1.0);
        let y_axis = |label: &str| {
            if log {
                AxisSpec::log(low / 1.3, high * 1.3, label)
            } else {
                let top = if high > 0.0 { high * 1.08 } else { 1.0 };
                AxisSpec::linear(0.0_f64.min(low), top, label)
            }
        };
        let groups = self.view_blocks(true);
        let mut opened = false;
        let fraction = TickSpec::Fixed(vec![
            (0.0, "0".into()),
            (0.5, "0.5".into()),
            (1.0, "1".into()),
        ]);
        let mut overviews = Vec::new();
        let detailed: Vec<usize> = if window.is_empty() {
            Vec::new()
        } else {
            (0..self.series.len())
                .filter(|&i| paths[i].is_some())
                .collect()
        };
        let window_range = if window.is_empty() {
            [0.0, 1.0]
        } else {
            let (a, b) = (
                finite_min(window.iter().copied()).unwrap_or(0.0),
                finite_max(window.iter().copied()).unwrap_or(1.0),
            );
            let pad = if b > a {
                0.08 * (b - a)
            } else {
                0.05 * a.abs().max(1e-12)
            };
            [a - pad, b + pad]
        };
        for (index, members) in groups.iter().enumerate() {
            let mut panel = Panel::new(
                AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(fraction.clone()),
                y_axis(if index == 0 {
                    "normalized measure\nV_after / V_ds"
                } else {
                    ""
                }),
            );
            if groups.len() > 1 {
                panel.title_left = if index == 0 {
                    "box runs"
                } else {
                    "component runs"
                }
                .into();
            }
            for &i in members {
                if let Some((x, y)) = &paths[i] {
                    opened |= self.path_marks(&mut panel, i, x, y);
                    count_into(&mut figure, y);
                }
            }
            if !detailed.is_empty() {
                panel.marks.push(Mark::Polygon {
                    points: vec![
                        [0.895, window_range[0]],
                        [1.005, window_range[0]],
                        [1.005, window_range[1]],
                        [0.895, window_range[1]],
                    ],
                    fill: Fill {
                        color: None,
                        opacity: 0.0,
                        hatch: None,
                        hatch_color: GUIDE_COLOR,
                        edge: Some(Stroke::solid(GUIDE_COLOR, 1.0)),
                    },
                });
            }
            overviews.push(panel);
        }
        figure.rows.push(PanelRow {
            height: 230.0 * self.height_scale,
            panels: overviews,
            weights: Vec::new(),
            gap: 0.0,
            heading: String::new(),
        });
        // Small panels: one run each, at most three per row (two at one column); each method
        // starts a new row.
        let columns = if self.single { 2 } else { 3 };
        let detail_ticks = TickSpec::Fixed(vec![
            (0.90, "0.90".into()),
            (0.95, "0.95".into()),
            (1.00, "1.00".into()),
        ]);
        for members in &groups {
            let shown: Vec<usize> = members
                .iter()
                .copied()
                .filter(|i| detailed.contains(i))
                .collect();
            let per_row = columns.min(shown.len().max(1));
            for chunk in shown.chunks(per_row) {
                let mut panels = Vec::new();
                for &i in chunk {
                    let mut panel = Panel::new(
                        AxisSpec::linear(0.895, 1.005, "").with_ticks(detail_ticks.clone()),
                        AxisSpec::linear(window_range[0], window_range[1], ""),
                    );
                    panel.title_left = self.series[i].run_name.clone();
                    for (j, path) in paths.iter().enumerate() {
                        if j != i
                            && let Some((x, y)) = path
                        {
                            panel.marks.push(Mark::Line {
                                points: x.iter().zip(y).map(|(a, b)| [*a, *b]).collect(),
                                stroke: Stroke::solid(CONTEXT_RUN_COLOR, 0.7),
                            });
                        }
                    }
                    if let Some((x, y)) = &paths[i] {
                        opened |= self.path_marks(&mut panel, i, x, y);
                    }
                    panels.push(panel);
                }
                while panels.len() < per_row {
                    // Empty cells keep the panel widths of the row.
                    let mut blank = Panel::new(
                        AxisSpec::linear(0.0, 1.0, "").unlabeled(),
                        AxisSpec::linear(0.0, 1.0, "").unlabeled(),
                    );
                    blank.grid = false;
                    panels.push(blank);
                }
                figure.rows.push(PanelRow {
                    height: 120.0 * self.height_scale,
                    panels,
                    weights: Vec::new(),
                    gap: 6.0,
                    heading: String::new(),
                });
            }
        }
        figure.legend = self.legend(false);
        figure.notes.push(NORMALIZED_NOTE.into());
        if any_path {
            figure.notes.push("lines: recorded consolidation path, from the last exploration iteration (short bar) to the last iteration (run marker); arrowhead: direction of travel".into());
        } else if any_end {
            figure
                .notes
                .push("markers: last iteration of each run".into());
        }
        if !detailed.is_empty() {
            figure.notes.push(
                "small panels: one run each, purity 0.9 to 1 (grey frame), shared scales".into(),
            );
            figure
                .notes
                .push("light grey in the small panels: the other runs".into());
        }
        figure.notes.extend(Self::status_notes(opened, false));
        figure
    }

    /// Add the path of one run to a panel: line, start bar, arrowhead, and end marker. Return
    /// whether the end marker is open.
    fn path_marks(&self, panel: &mut Panel, position: usize, x: &[f64], y: &[f64]) -> bool {
        let s = &self.series[position];
        let points: Vec<[f64; 2]> = x.iter().zip(y).map(|(a, b)| [*a, *b]).collect();
        let drawn: Vec<bool> = points
            .iter()
            .map(|p| p[0].is_finite() && p[1].is_finite())
            .collect();
        let segments: Vec<usize> = (1..points.len())
            .filter(|&i| drawn[i - 1] && drawn[i])
            .collect();
        if !segments.is_empty() {
            panel.marks.push(Mark::Line {
                points: points.clone(),
                stroke: s.stroke(),
            });
            // A short vertical bar marks the start, an arrowhead the longest segment.
            let span = (finite_max(y.iter().copied()).unwrap_or(1.0)
                - finite_min(y.iter().copied()).unwrap_or(0.0))
            .max(1e-12);
            let longest = segments
                .iter()
                .copied()
                .max_by(|&a, &b| {
                    let length = |i: usize| {
                        ((points[i][0] - points[i - 1][0]).powi(2)
                            + ((points[i][1] - points[i - 1][1]) / span).powi(2))
                        .sqrt()
                    };
                    length(a).total_cmp(&length(b))
                })
                .unwrap_or(segments[0]);
            let tip = points[longest];
            panel.marks.push(Mark::Glyphs {
                points: vec![tip],
                shape: if points[longest][0] >= points[longest - 1][0] {
                    MarkerShape::TriangleRight
                } else {
                    MarkerShape::TriangleLeft
                },
                radius: 3.2,
                paint: GlyphPaint {
                    fill: Some(s.color),
                    edge: None,
                    opacity: 1.0,
                },
            });
            panel.marks.push(Mark::Text {
                x: Pos::Data(points[0][0]),
                y: Pos::Data(points[0][1]),
                dx: 0.0,
                dy: 5.0,
                text: "|".into(),
                anchor: Anchor::Middle,
                color: darker_color(s.color, 0.6),
                // The bar mark: 14 pixels beside the 12-pixel general text.
                size: FigureText::STANDARD.text * 14.0 / 12.0,
                clip: true,
            });
        }
        let last = points.len() - 1;
        let open = x[last] < 1.0;
        if drawn[last] {
            panel.marks.push(Mark::Glyphs {
                points: vec![points[last]],
                shape: s.marker,
                radius: 3.2,
                paint: s.paint(open),
            });
        }
        open && drawn[last]
    }

    /// View 8, `EvaluationsPurityNormalizedMeasure`: the normalized measure and the purity
    /// over the cumulative evaluations.
    fn evaluations_view(&self) -> FigureSpec {
        let mut figure = figure(self.width);
        let curves: Vec<(Vec<f64>, Vec<f64>)> = self
            .series
            .iter()
            .map(|s| {
                (
                    s.history
                        .cumulative_evaluations
                        .iter()
                        .map(|&e| e as f64)
                        .collect(),
                    normalized(s),
                )
            })
            .collect();
        for (_, y) in &curves {
            count_into(&mut figure, y);
        }
        let largest = finite_max(curves.iter().flat_map(|c| c.0.iter().copied())).unwrap_or(1.0);
        let top = if largest > 0.0 { largest * 1.04 } else { 1.0 };
        let ticks = count_ticks(top);
        let x_axis = |labeled: bool| {
            let axis = AxisSpec::linear(0.0, top, if labeled { "total evaluations" } else { "" })
                .with_ticks(TickSpec::Fixed(ticks.clone()));
            if labeled { axis } else { axis.unlabeled() }
        };
        let (blocks, block_notes, mut opened) = self.history_blocks(
            &curves,
            &x_axis,
            "normalized measure\nV_after / V_ds",
            (true, true, None),
            true,
            true,
            false,
        );
        let fraction = TickSpec::Fixed(vec![
            (0.0, "0".into()),
            (0.5, "0.5".into()),
            (1.0, "1".into()),
        ]);
        let count = blocks.len();
        let mut panel_blocks = Vec::new();
        let mut heights = Vec::new();
        for (index, (strip, main, members)) in blocks.into_iter().enumerate() {
            let mut purity = Panel::new(
                x_axis(index + 1 == count),
                AxisSpec::linear(0.0, 1.05, "sample purity").with_ticks(fraction.clone()),
            );
            for &i in &members {
                let y = self.series[i].purity();
                let (marks, open) = self.curve(
                    i,
                    &curves[i].0,
                    &y,
                    [f64::NEG_INFINITY, f64::INFINITY],
                    true,
                    true,
                );
                opened |= open;
                purity.marks.extend(marks);
                count_into(&mut figure, &y);
            }
            heights.clear();
            let mut panels = Vec::new();
            if let Some(strip) = strip {
                panels.push(strip);
                heights.push(50.0);
            }
            panels.push(main);
            heights.push(180.0);
            panels.push(purity);
            heights.push(120.0);
            panel_blocks.push(panels);
        }
        self.block_rows(&mut figure, panel_blocks, &heights);
        figure.legend = self.legend(false);
        figure.notes.push(NORMALIZED_NOTE.into());
        figure.notes.extend(block_notes);
        figure.notes.extend(Self::status_notes(opened, false));
        figure
    }

    /// View 9, `ComparisonFinal`: one row per run with the last normalized measure, the last
    /// purity, and the total evaluations.
    fn final_view(&self) -> FigureSpec {
        let mut figure = figure(self.wide_width());
        let count = self.series.len();
        let last = |values: &[f64]| values.last().copied().unwrap_or(f64::NAN);
        let measure: Vec<f64> = self.series.iter().map(|s| last(&normalized(s))).collect();
        let purity: Vec<f64> = self.series.iter().map(|s| last(&s.purity())).collect();
        let evaluations: Vec<f64> = self
            .series
            .iter()
            .map(|s| {
                s.history
                    .cumulative_evaluations
                    .last()
                    .map_or(f64::NAN, |&e| e as f64)
            })
            .collect();
        let positions: Vec<f64> = (0..count).map(|r| (count - 1 - r) as f64).collect();
        let names: Vec<(f64, String)> = positions
            .iter()
            .zip(&self.series)
            .map(|(p, s)| (*p, s.run_name.clone()))
            .collect();
        let rows_axis = |labels: bool| {
            let axis = AxisSpec::linear(-0.7, count as f64 - 0.3, "")
                .with_ticks(TickSpec::Fixed(names.clone()));
            if labels { axis } else { axis.unlabeled() }
        };
        let finite_measure: Vec<f64> = measure.iter().copied().filter(|v| v.is_finite()).collect();
        let measure_axis = if is_wide(&finite_measure) {
            let (a, b) = (
                finite_min(finite_measure.iter().copied()).unwrap_or(1.0),
                finite_max(finite_measure.iter().copied()).unwrap_or(10.0),
            );
            AxisSpec::log(a / 1.5, b * 1.5, "last normalized measure\nV_after / V_ds")
        } else {
            let (a, b) = (
                finite_min(finite_measure.iter().copied()).unwrap_or(0.0),
                finite_max(finite_measure.iter().copied()).unwrap_or(1.0),
            );
            let span = if b > a {
                b - a
            } else {
                0.1 * b.abs().max(1e-12)
            };
            AxisSpec::linear(
                a - 0.12 * span,
                b + 0.12 * span,
                "last normalized measure\nV_after / V_ds",
            )
        };
        let largest = finite_max(evaluations.iter().copied()).unwrap_or(0.0);
        let evaluations_top = if largest > 0.0 { 1.12 * largest } else { 1.0 };
        let evaluation_ticks = count_ticks(evaluations_top);
        let mut panels = vec![
            Panel::new(measure_axis, rows_axis(true)),
            Panel::new(
                AxisSpec::linear(0.0, 1.05, "last sample purity").with_ticks(TickSpec::Fixed(
                    vec![(0.0, "0".into()), (0.5, "0.5".into()), (1.0, "1".into())],
                )),
                rows_axis(false),
            ),
            Panel::new(
                AxisSpec::linear(0.0, evaluations_top, "total evaluations")
                    .with_ticks(TickSpec::Fixed(evaluation_ticks)),
                rows_axis(false),
            ),
        ];
        let measure_texts = fixed_decimals(&measure);
        let count_texts: Vec<String> = evaluations
            .iter()
            .map(|v| {
                if v.is_finite() {
                    format!("{v:.0}")
                } else {
                    "unavailable".into()
                }
            })
            .collect();
        for (column, values) in [&measure, &purity, &evaluations].into_iter().enumerate() {
            let panel = &mut panels[column];
            panel.grid = false;
            if 0 < self.boxes && self.boxes < count {
                panel.marks.push(Mark::HLine {
                    y: 0.5 * (positions[self.boxes - 1] + positions[self.boxes]),
                    x: [Pos::Frac(0.0), Pos::Frac(1.0)],
                    stroke: Stroke::solid(PHASE_COLOR, 0.7),
                });
            }
            for (row, s) in self.series.iter().enumerate() {
                let value = values[row];
                if !value.is_finite() {
                    panel.marks.push(Mark::Text {
                        x: Pos::Frac(0.5),
                        y: Pos::Data(positions[row]),
                        dx: 0.0,
                        dy: 4.0,
                        text: "unavailable".into(),
                        anchor: Anchor::Middle,
                        color: NEUTRAL_COLOR,
                        size: FigureText::STANDARD.text,
                        clip: true,
                    });
                    continue;
                }
                panel.marks.push(Mark::Glyphs {
                    points: vec![[value, positions[row]]],
                    shape: s.marker,
                    radius: 3.0 * 1.35,
                    paint: s.paint(purity[row] < 1.0),
                });
                let text = match column {
                    0 => Some((measure_texts[row].clone(), Anchor::Start, 8.0)),
                    1 => (value < 1.0).then(|| (format!("{value:.3}"), Anchor::End, -8.0)),
                    _ => Some((count_texts[row].clone(), Anchor::Start, 8.0)),
                };
                if let Some((text, anchor, dx)) = text {
                    panel.marks.push(Mark::Text {
                        x: Pos::Data(value),
                        y: Pos::Data(positions[row]),
                        dx,
                        dy: 4.0,
                        text,
                        anchor,
                        color: [0x22; 3],
                        size: FigureText::STANDARD.text,
                        clip: false,
                    });
                }
            }
            count_into(&mut figure, values);
        }
        figure.rows.push(PanelRow {
            height: (28.0 * count as f64 + 30.0) * self.height_scale.max(0.8),
            panels,
            weights: if self.single {
                vec![1.25, 0.75, 1.25]
            } else {
                vec![1.4, 1.0, 1.0]
            },
            gap: 0.0,
            heading: String::new(),
        });
        if purity.iter().any(|p| *p < 1.0) {
            figure.legend.push(Key::Glyph {
                text: "open: last sample purity below 1".into(),
                shape: MarkerShape::Circle,
                paint: GlyphPaint {
                    fill: None,
                    edge: Some((NEUTRAL_COLOR, 1.2)),
                    opacity: 1.0,
                },
            });
        }
        figure.notes.push(NORMALIZED_NOTE.into());
        figure
    }
}

/// Return about five nice integer ticks from zero to `top`, labeled with thousands separators.
fn count_ticks(top: f64) -> Vec<(f64, String)> {
    let ticks = crate::frame::Ticks::new(
        crate::Axis {
            low: 0.0,
            high: top,
        },
        5,
        true,
    );
    ticks
        .values
        .into_iter()
        .map(|value| (value, thousands(value)))
        .collect()
}

/// Return the top of a growth-rate axis that starts at zero.
fn growth_top(curves: &[(Vec<f64>, Vec<f64>)]) -> f64 {
    match finite_max(curves.iter().flat_map(|c| c.1.iter().copied())) {
        Some(top) if top > 0.0 => top * 1.08,
        _ => 1.0,
    }
}

/// Return the texts of values of one quantity with one number of decimals: three significant
/// digits for the largest magnitude, up to two more when distinct values would read alike;
/// `unavailable` for a nonfinite value; the power form of `number` outside `[0.001, 10 000)`.
pub(crate) fn fixed_decimals(values: &[f64]) -> Vec<String> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let largest = finite.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if largest != 0.0 && !(1e-3..1e4).contains(&largest) {
        return values
            .iter()
            .map(|v| {
                if v.is_finite() {
                    number(*v)
                } else {
                    "unavailable".into()
                }
            })
            .collect();
    }
    let mut decimals = if largest != 0.0 {
        (2 - largest.log10().floor() as i64).max(0) as usize
    } else {
        0
    };
    let mut distinct = finite.clone();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    for _ in 0..2 {
        let mut texts: Vec<String> = distinct.iter().map(|v| format!("{v:.decimals$}")).collect();
        texts.sort();
        texts.dedup();
        if texts.len() == distinct.len() {
            break;
        }
        decimals += 1;
    }
    values
        .iter()
        .map(|v| {
            if v.is_finite() {
                format!("{v:.decimals$}")
            } else {
                "unavailable".into()
            }
        })
        .collect()
}

/// Add the finite and nonfinite counts of values to a figure.
pub(crate) fn count_into(figure: &mut FigureSpec, values: &[f64]) {
    let finite = values.iter().filter(|v| v.is_finite()).count();
    figure.plotted += finite;
    figure.skipped += values.len() - finite;
}
